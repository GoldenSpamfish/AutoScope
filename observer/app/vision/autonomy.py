"""Autonomous 3D (XYZ) visual servoing, Z-focus chaser, auto-calibration & AI agent bridge."""

from __future__ import annotations

import base64
import json
import math
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal, Optional

import cv2
import numpy as np

from app.hardware.camera import CameraController
from app.hardware.dynamixel import DynamixelStageController, StageLimitError
from app.hardware.relay import SHUR01AController
from app.vision.classifier import SpeciesDiversityTracker, classify_track_morphology
from app.vision.quality_ranker import normalize_taxon_key
from app.vision.recorder import (
    RARE_EXTRA_IDLE_GRACE_S,
    RARE_MAX_RECORD_DURATION_S,
    STANDARD_IDLE_GRACE_S,
    STANDARD_MAX_RECORD_DURATION_S,
    EncounterCatalog,
    EncounterRecorder,
    is_rare_specimen,
    is_sharp_giant_flyby,
)
from app.vision.tracker import MicrobeTracker, TrackedMicrobe, draw_tracking_overlay

VisionMode = Literal["off", "observe", "track_dry_run", "track_live", "autonomous"]

# Per-objective physical focus, sweep, tracker, and visual-servoing profiles:
# DOF scales as 1/NA^2 (~6x deeper on 4x than 10x; ~4-6x shallower on 40x), while pixel area scales as 1/(um_per_px)^2.
OBJECTIVE_VISION_PROFILES: dict[str, dict[str, float | int]] = {
    "4x": {
        "min_area_px": 14.0,
        "max_area_px": 45000.0,
        "tiny_step_deg": 12.0,
        "med_step_deg": 42.0,
        "polish_step_deg": 10.0,
        "probe_fine_deg": 9.0,
        "probe_soft_deg": 20.0,
        "max_ramp_deg": 320.0,
        "hold_excursion_deg": 140.0,
        "ramp_vel": 58,
        "micro_span_deg": 300.0,
        "local_span_deg": 900.0,
        "micro_vel": 72,
        "band_vel": 95,
        "full_vel": 150,
        "min_peak_sep_deg": 75.0,
        "band_margin_deg": 120.0,
        "kp_xy": 0.55,
        "max_step_deg": 3.5,
        "bg_clean_ceil": 140.0,
        "frosted_bg_med": 215.0,
        "sharp_track_min": 480.0,
        "clip_start_solo": 650.0,
        "clip_start_multi": 480.0,
        "clip_keep_peak": 750.0,
        "clip_keep_med": 450.0,
        "close_encounter_um": 280.0,
        "group_frame_um": 520.0,
        "min_diam_um": 18.0,
    },
    "10x": {
        "min_area_px": 65.0,
        "max_area_px": 260000.0,
        "tiny_step_deg": 3.5,
        "med_step_deg": 14.0,
        "polish_step_deg": 3.5,
        "probe_fine_deg": 3.5,
        "probe_soft_deg": 6.0,
        "max_ramp_deg": 110.0,
        "hold_excursion_deg": 55.0,
        "ramp_vel": 24,
        "micro_span_deg": 90.0,
        "local_span_deg": 240.0,
        "micro_vel": 24,
        "band_vel": 32,
        "full_vel": 46,
        "min_peak_sep_deg": 32.0,
        "band_margin_deg": 42.0,
        "kp_xy": 0.66,
        "max_step_deg": 0.85,
        "bg_clean_ceil": 75.0,
        "frosted_bg_med": 85.0,
        "sharp_track_min": 700.0,
        "clip_start_solo": 850.0,
        "clip_start_multi": 680.0,
        "clip_keep_peak": 950.0,
        "clip_keep_med": 540.0,
        "close_encounter_um": 125.0,
        "group_frame_um": 220.0,
        "min_diam_um": 16.0,
    },
    "40x": {
        "min_area_px": 110.0,
        "max_area_px": 420000.0,
        "tiny_step_deg": 1.0,
        "med_step_deg": 4.0,
        "polish_step_deg": 1.0,
        "probe_fine_deg": 0.9,
        "probe_soft_deg": 1.6,
        "max_ramp_deg": 32.0,
        "hold_excursion_deg": 18.0,
        "ramp_vel": 10,
        "micro_span_deg": 28.0,
        "local_span_deg": 85.0,
        "micro_vel": 14,
        "band_vel": 20,
        "full_vel": 36,
        "min_peak_sep_deg": 12.0,
        "band_margin_deg": 16.0,
        "kp_xy": 0.48,
        "max_step_deg": 0.85,
        "bg_clean_ceil": 75.0,
        "frosted_bg_med": 85.0,
        "sharp_track_min": 520.0,
        "clip_start_solo": 540.0,
        "clip_start_multi": 540.0,
        "clip_keep_peak": 660.0,
        "clip_keep_med": 400.0,
        "close_encounter_um": 65.0,
        "group_frame_um": 120.0,
        "min_diam_um": 5.5,
    },
    "100x": {
        "min_area_px": 180.0,
        "max_area_px": 140000.0,
        "tiny_step_deg": 0.7,
        "med_step_deg": 2.5,
        "polish_step_deg": 0.8,
        "probe_fine_deg": 0.6,
        "probe_soft_deg": 1.2,
        "max_ramp_deg": 18.0,
        "hold_excursion_deg": 12.0,
        "ramp_vel": 12,
        "micro_span_deg": 18.0,
        "local_span_deg": 55.0,
        "micro_vel": 14,
        "band_vel": 18,
        "full_vel": 28,
        "min_peak_sep_deg": 8.0,
        "band_margin_deg": 10.0,
        "kp_xy": 0.42,
        "max_step_deg": 0.45,
        "bg_clean_ceil": 75.0,
        "frosted_bg_med": 85.0,
        "sharp_track_min": 950.0,
        "clip_start_solo": 1100.0,
        "clip_start_multi": 950.0,
        "clip_keep_peak": 1350.0,
        "clip_keep_med": 900.0,
        "close_encounter_um": 35.0,
        "group_frame_um": 65.0,
        "min_diam_um": 4.0,
    },
}


def get_objective_vision_profile(obj_name: str) -> dict[str, float | int]:
    return OBJECTIVE_VISION_PROFILES.get(obj_name, OBJECTIVE_VISION_PROFILES["10x"])


def analyze_focus_frame(bgr: np.ndarray, objective: str = "10x") -> dict:
    """Specimen-aware, darkfield-safe focus & diffuser analyzer (<1.5 ms per frame).

    Distinguishes genuine frosted condenser back-pane grain (uniformly rough fine high-frequency
    noise across every tile that collapses under 5x5 Gaussian blur: macro_ratio < 0.28) from
    teeming biological darkfield/brightfield planes (macro_ratio ~0.45-0.75, high tile contrast)
    so a microbe-packed focal plane NEVER falsely triggers GATE:DIFFUSER or gets zeroed out!
    """
    prof = get_objective_vision_profile(objective)
    bg_clean_ceil = float(prof.get("bg_clean_ceil", 75.0))
    frosted_bg_med = float(prof.get("frosted_bg_med", 82.0))

    h, w = bgr.shape[:2]
    x0, x1 = int(w * 0.10), int(w * 0.90)
    y0, y1 = int(h * 0.10), int(h * 0.90)
    roi = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    grad2 = gx * gx + gy * gy

    # Reshape into 6x8 tiles of 45x60 px (vectorized — <1.2 ms per frame!)
    patches = grad2.reshape(6, 45, 8, 60).transpose(0, 2, 1, 3).reshape(48, 2700)
    # Trim top 22 pixels (~0.8%) per tile to ignore 2-px camera sensor dust specks
    part = np.partition(patches, 2678, axis=1)[:, :2678]
    tile_scores = np.mean(part, axis=1)
    tile_sorted = np.sort(tile_scores)

    tile_q10 = float(tile_sorted[4])             # 10th percentile quietest water tiles
    tile_med = float(tile_sorted[24])            # 50th percentile tile
    tile_top2 = float(np.mean(tile_sorted[-2:])) # Top 2 sharpest feature tiles (high SNR for lone microbes)
    tile_top4 = float(np.mean(tile_sorted[-4:])) # Top 4 sharpest feature tiles
    baseline_tile = min(tile_med, tile_q10 * 1.4 + 10.0)
    peak_tiles = 0.65 * tile_top2 + 0.35 * tile_top4
    excess = max(0.0, peak_tiles - baseline_tile)
    ratio_q10 = tile_top4 / max(tile_q10, 1.0)
    rich_tiles = int(np.sum(tile_scores > max(tile_q10 * 2.5 + 30.0, 95.0)))
    saturated_frac = float(np.mean(small >= 248))

    # Reject uniform frosted back-pane ONLY when EVERY tile is uniformly rough fine grain
    # (high tile_q10, low tile spread) AND collapses under 5x5 Gaussian blur (macro_ratio < 0.28).
    # NEVER block dense real biological focal planes (darkfield or brightfield) whose macroscopic
    # organism edges survive 5x5 blur (macro_ratio ~0.45-0.75)!
    is_diffuser = False
    macro_ratio = 1.0
    if (tile_q10 > frosted_bg_med and ratio_q10 < 3.2) or (tile_q10 > 260.0 and ratio_q10 < 4.0):
        gb = cv2.GaussianBlur(small, (5, 5), 0)
        bx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
        by = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
        raw_mean = float(np.mean(grad2))
        blur_mean = float(np.mean(bx * bx + by * by))
        macro_ratio = blur_mean / max(raw_mean, 1.0)
        if macro_ratio < 0.28:
            is_diffuser = True
            return {
                "specimen_score": 0.0,
                "tile_top4": tile_top4,
                "tile_med": tile_med,
                "tile_q10": tile_q10,
                "macro_ratio": macro_ratio,
                "rich_tiles": 0,
                "saturated_frac": saturated_frac,
                "is_diffuser": True,
            }
        return {
            "specimen_score": float(blur_mean),
            "tile_top4": tile_top4,
            "tile_med": tile_med,
            "tile_q10": tile_q10,
            "macro_ratio": macro_ratio,
            "rich_tiles": rich_tiles,
            "saturated_frac": saturated_frac,
            "is_diffuser": False,
        }

    if tile_q10 <= bg_clean_ceil:
        bg_penalty = 1.0
        sparsity_boost = min(1.0, max(0.0, (peak_tiles / max(baseline_tile, 1.0) - 1.15) / 0.55))
    else:
        bg_penalty = (bg_clean_ceil / tile_q10) ** 2.2
        sparsity_boost = min(1.0, max(0.0, (ratio_q10 - 1.8) / 1.6))
    specimen_score = float(excess * bg_penalty * sparsity_boost)
    return {
        "specimen_score": specimen_score,
        "tile_top4": tile_top4,
        "tile_med": tile_med,
        "tile_q10": tile_q10,
        "macro_ratio": macro_ratio,
        "rich_tiles": rich_tiles,
        "saturated_frac": saturated_frac,
        "is_diffuser": False,
    }


def compute_focus_metrics(bgr: np.ndarray, objective: str = "10x") -> tuple[float, float, float]:
    """Specimen-aware focus metric that nails sparse microbes/droplets and rejects uniform frosted back-panes."""
    fm = analyze_focus_frame(bgr, objective=objective)
    return float(fm["specimen_score"]), float(fm["tile_top4"]), float(fm["tile_med"])


def compute_center_focus_score(bgr: np.ndarray, objective: str = "10x") -> float:
    """Specimen-aware focus sharpness score (high on sharp microbes/specks, suppresses frosted back-pane)."""
    specimen_score, _top4, _q25 = compute_focus_metrics(bgr, objective=objective)
    return specimen_score


def detect_oof_macro_shadow(bgr: np.ndarray) -> dict[str, Any]:
    """Detect localized large out-of-focus background shadows/bokeh clouds (<0.5 ms) to trigger Z investigation.

    Separates real off-plane macro organisms/colonies (100-500 px wide soft dark shadows on 40x oblique/brightfield
    or soft bright bokeh clouds on darkfield) from broad smooth condenser vignetting via a local sigma=18 baseline,
    and rejects objects that are already crisp in focus (mean internal Sobel gradient >= 20).
    """
    idle: dict[str, Any] = {"detected": False, "bbox": None, "area_pct": 0.0, "depth": 0.0, "softness": 0.0}
    if bgr is None or bgr.size == 0:
        return idle
    h, w = bgr.shape[:2]
    tw, th = 160, 90
    gray = cv2.cvtColor(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    x0_i, x1_i, y0_i, y1_i = 16, 144, 9, 81
    inner = gray[y0_i:y1_i, x0_i:x1_i]
    med = float(np.median(inner))
    if med < 4.0:
        return idle
    # Morphological upper/lower water envelope (immune to broad condenser vignetting AND never dips into
    # large 150-500px macro bokeh shadows the way plain GaussianBlur does!)
    smooth = cv2.GaussianBlur(inner, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT_101)
    k_env = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    if med >= 95.0:
        baseline = cv2.GaussianBlur(cv2.dilate(smooth, k_env), (0, 0), sigmaX=10.0, borderType=cv2.BORDER_REFLECT_101)
        contrast_map = baseline - smooth  # Brightfield / 40x oblique: dark off-plane shadow below local water
        thr_lo, peak_req = 11.0, 16.0
    elif med <= 80.0:
        baseline = cv2.GaussianBlur(cv2.erode(smooth, k_env), (0, 0), sigmaX=10.0, borderType=cv2.BORDER_REFLECT_101)
        contrast_map = smooth - baseline  # Darkfield: bright off-plane bokeh glow above dark water
        thr_lo, peak_req = 14.0, 22.0
    else:
        return idle

    mask = (contrast_map >= thr_lo).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl <= 1:
        return idle
    ih, iw = inner.shape
    total_px = float(inner.size)
    gray_full: Optional[np.ndarray] = None
    best: Optional[dict[str, Any]] = None
    best_rank = 0.0
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        area_frac = area / max(1.0, total_px)
        if area_frac < 0.010 or area_frac > 0.26:
            continue
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw < 6 or bh < 6 or bw >= int(iw * 0.85) or bh >= int(ih * 0.85):
            continue
        touches = int(bx <= 1) + int(by <= 1) + int((bx + bw) >= iw - 1) + int((by + bh) >= ih - 1)
        if touches >= 3:
            continue
        blob_m = (labels == i)
        peak_d = float(np.max(contrast_map[blob_m]))
        if peak_d < peak_req:
            continue
        sx = float(w) / float(tw)
        sy = float(h) / float(th)
        rx0 = max(0, int(round((bx + x0_i) * sx)))
        ry0 = max(0, int(round((by + y0_i) * sy)))
        rx1 = min(w, int(round((bx + bw + x0_i) * sx)))
        ry1 = min(h, int(round((by + bh + y0_i) * sy)))
        if (rx1 - rx0) < 24 or (ry1 - ry0) < 24:
            continue
        if gray_full is None:
            gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        patch = gray_full[ry0:ry1, rx0:rx1]
        # Native-resolution high-frequency sharpness check: a crisp in-focus organism has huge
        # native Laplacian variance & Sobel p95, whereas a soft out-of-focus bokeh shadow is smooth!
        lap_var = float(cv2.Laplacian(patch, cv2.CV_32F).var())
        pgx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        pgy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        p95_g = float(np.percentile(cv2.magnitude(pgx, pgy), 95))
        if lap_var >= 75.0 or p95_g >= 24.0:
            continue
        rank = peak_d * math.sqrt(float(area)) * (1.0 / (1.0 + p95_g * 0.15))
        if rank > best_rank:
            best_rank = rank
            pad_x = max(24, int(round((rx1 - rx0) * 0.25)))
            pad_y = max(24, int(round((ry1 - ry0) * 0.25)))
            fx0 = max(0, rx0 - pad_x)
            fy0 = max(0, ry0 - pad_y)
            fx1 = min(w, rx1 + pad_x)
            fy1 = min(h, ry1 + pad_y)
            best = {
                "detected": True,
                "bbox": (fx0, fy0, max(32, fx1 - fx0), max(32, fy1 - fy0)),
                "area_pct": round(area_frac * 100.0, 2),
                "depth": round(peak_d, 1),
                "softness": round(p95_g, 2),
            }
    return best if best is not None else idle


DISCOVERY_OBJECTIVE_PROFILES: dict[str, dict[str, float]] = {
    "4x": {
        "mag": 4.0,
        "coarse_step_deg": 240.0,
        "fine_step_deg": 60.0,
        "ultra_fine_step_deg": 20.0,
        "max_fine_span_deg": 960.0,
        "min_wall_sep_deg": 75.0,
        "wall_pad_away_deg": 360.0,
        "wall_pad_lens_deg": 120.0,
        "coarse_vel": 75.0,
        "fine_vel": 48.0,
        "ultra_fine_vel": 32.0,
    },
    "10x": {
        "mag": 10.0,
        "coarse_step_deg": 150.0,
        "fine_step_deg": 30.0,
        "ultra_fine_step_deg": 10.0,
        "max_fine_span_deg": 540.0,
        "min_wall_sep_deg": 40.0,
        "wall_pad_away_deg": 240.0,
        "wall_pad_lens_deg": 90.0,
        "coarse_vel": 55.0,
        "fine_vel": 32.0,
        "ultra_fine_vel": 22.0,
    },
    "40x": {
        "mag": 40.0,
        "coarse_step_deg": 80.0,
        "fine_step_deg": 18.0,
        "ultra_fine_step_deg": 6.0,
        "max_fine_span_deg": 360.0,
        "min_wall_sep_deg": 36.0,
        "wall_pad_away_deg": 180.0,
        "wall_pad_lens_deg": 60.0,
        "coarse_vel": 42.0,
        "fine_vel": 24.0,
        "ultra_fine_vel": 16.0,
    },
    "100x": {
        "mag": 100.0,
        "coarse_step_deg": 80.0,
        "fine_step_deg": 16.0,
        "ultra_fine_step_deg": 4.0,
        "max_fine_span_deg": 260.0,
        "min_wall_sep_deg": 36.0,
        "wall_pad_away_deg": 120.0,
        "wall_pad_lens_deg": 30.0,
        "coarse_vel": 32.0,
        "fine_vel": 18.0,
        "ultra_fine_vel": 12.0,
    },
}


def analyze_discovery_frame(bgr: np.ndarray, objective: str = "40x") -> dict:
    """Lighting-normalized Difference-of-Gaussians (sigma=1.5 vs 6.0) + specimen focus analyzer.

    Robust against strong oblique/darkfield illumination ramps (e.g. mean=5 -> 175 across Z under 40x
    with a 10x darkfield patch stop) where naive whole-frame Laplacian gets fooled by bright background
    shot noise, while cleanly pinpointing razor-thin (~5 deg FWHM) microfluidic channel walls.
    """
    h, w = bgr.shape[:2]
    x0, x1 = int(w * 0.10), int(w * 0.90)
    y0, y1 = int(h * 0.10), int(h * 0.90)
    roi = bgr[y0:y1, x0:x1]
    if roi.size == 0:
        roi = bgr
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
    mean_luma = float(np.mean(small))
    denom_luma = max(15.0, mean_luma)

    g_fine = cv2.GaussianBlur(small, (0, 0), 1.5)
    g_coarse = cv2.GaussianBlur(small, (0, 0), 6.0)
    dog = np.abs(g_fine - g_coarse)
    dog_p995 = float(np.percentile(dog, 99.5))
    dog_med = float(np.median(dog))
    dog_e = float(np.mean(dog * dog))
    dog_tail_ratio = dog_p995 / max(dog_med, 0.25)

    # Medium-scale bokeh bandpass (sigma=4.0 vs 16.0): catches defocused channel walls up to
    # ~40-45 deg away so an 80 deg coarse crawl never hops blindly over a razor-thin 5 deg FWHM wall,
    # while staying completely flat on empty illumination ramps and uniform frosted grain!
    g_b1 = cv2.GaussianBlur(small, (0, 0), 4.0)
    g_b2 = cv2.GaussianBlur(small, (0, 0), 16.0)
    dog_b = np.abs(g_b1 - g_b2)
    bokeh_p995 = float(np.percentile(dog_b, 99.5))
    bokeh_med = float(np.median(dog_b))
    bokeh_tail_ratio = bokeh_p995 / max(bokeh_med, 0.15)
    bokeh_norm_p995 = max(0.0, bokeh_p995 - max(3.2 * bokeh_med, 0.45)) / denom_luma
    has_bokeh = bool(bokeh_p995 >= 1.8 and bokeh_tail_ratio >= 7.5 and bokeh_norm_p995 >= 0.010)

    fm = analyze_focus_frame(bgr, objective=objective)
    specimen_score = float(fm["specimen_score"])
    is_diffuser = bool(fm["is_diffuser"])
    saturated_frac = float(fm["saturated_frac"])
    rich_tiles = int(fm["rich_tiles"])

    # Reject uniform frosted back-pane / pure bright shot noise ONLY when BOTH Sobel macro_ratio
    # flags uniform fine grain AND DoG tail ratio matches flat Gaussian noise (< 5.5).
    uniform_noise_only = is_diffuser and (dog_tail_ratio < 5.5) and (not has_bokeh)
    if uniform_noise_only:
        dog_norm_p995 = 0.0
        dog_norm_e = 0.0
        dog_score = 0.0
    else:
        floor_mult = 3.2 if is_diffuser else 1.5
        noise_floor = max(floor_mult * dog_med, 0.75)
        dog_norm_p995 = max(0.0, dog_p995 - noise_floor) / denom_luma
        dog_norm_e = dog_e / denom_luma
        dog_score = float(450.0 * dog_norm_p995 + 120.0 * dog_norm_e)

    spec_contrib = 0.0 if is_diffuser else float(min(400.0, 0.35 * specimen_score))
    sat_damp = 1.0 - 0.65 * max(0.0, saturated_frac - 0.35) / 0.65
    combined_score = max(0.0, (dog_score + spec_contrib) * sat_damp)
    return {
        "score": round(combined_score, 2),
        "dog_score": round(dog_score, 2),
        "dog_p995": round(dog_p995, 3),
        "dog_med": round(dog_med, 3),
        "dog_e": round(dog_e, 3),
        "dog_norm_p995": round(dog_norm_p995, 5),
        "dog_norm_e": round(dog_norm_e, 5),
        "dog_tail_ratio": round(dog_tail_ratio, 2),
        "bokeh_p995": round(bokeh_p995, 3),
        "bokeh_tail_ratio": round(bokeh_tail_ratio, 2),
        "bokeh_norm_p995": round(bokeh_norm_p995, 5),
        "has_bokeh": has_bokeh,
        "specimen_score": round(specimen_score, 2),
        "mean_luma": round(mean_luma, 2),
        "rich_tiles": rich_tiles,
        "saturated_frac": round(saturated_frac, 4),
        "is_diffuser": is_diffuser,
        "uniform_noise_only": uniform_noise_only,
    }


def score_macro_object_frame(
    bgr: np.ndarray,
    min_dark_px: int = 8000,
    min_area_px: int = 16000,
    min_sharp_norm: float = 35.0,
) -> dict:
    """Pure-CV macro-organism detector & focus scorer for narrow high-mag (40x/100x) acquisition.

    Combines:
      1. Lighting-normalized Difference-of-Gaussians focus (`sharp_norm`, sigma=1.0 vs 3.5),
         which cancels linear brightfield/oblique illumination ramps and normalizes by background
         luminance (`bg_med`).
      2. Robust 2D linear illumination-plane background subtraction + adaptive contrast &
         dark-core connected-component segmentation relative to `bg_med`.
      3. Speck & vignette filtering: ignores tiny specks and giant >55% vignette/border regions
         while preserving large organisms (even partially entering from a frame edge).

    Returns `{sharp_norm, full_area_px, full_dark_px, span_px, cx_n, cy_n, bg_med, has_macro_target}`.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0 or bgr.ndim < 2:
        return {
            "sharp_norm": 0.0,
            "full_area_px": 0,
            "full_dark_px": 0,
            "span_px": 0.0,
            "cx_n": 0.5,
            "cy_n": 0.5,
            "bg_med": 0.0,
            "has_macro_target": False,
        }

    orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
    if orig_h < 8 or orig_w < 8:
        return {
            "sharp_norm": 0.0,
            "full_area_px": 0,
            "full_dark_px": 0,
            "span_px": 0.0,
            "cx_n": 0.5,
            "cy_n": 0.5,
            "bg_med": 0.0,
            "has_macro_target": False,
        }

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    work_w = min(orig_w, 480)
    work_h = max(32, int(round(work_w * orig_h / float(max(1, orig_w)))))
    small_u8 = (
        cv2.resize(gray, (work_w, work_h), interpolation=cv2.INTER_AREA)
        if (orig_w != work_w or orig_h != work_h)
        else gray
    )
    small = small_u8.astype(np.float32)
    scale_x = orig_w / float(work_w)
    scale_y = orig_h / float(work_h)
    scale_area = scale_x * scale_y
    work_total_px = float(work_w * work_h)

    # Background median from inner 80% so corner eyepiece vignettes never drag bg_med dark
    iy0 = int(work_h * 0.10)
    iy1 = max(iy0 + 1, int(work_h * 0.90))
    ix0 = int(work_w * 0.10)
    ix1 = max(ix0 + 1, int(work_w * 0.90))
    bg_med = float(np.median(small[iy0:iy1, ix0:ix1]))

    # Local high-frequency sensor noise estimate (immune to ramps, giant organisms, and vignettes)
    sm_blur = cv2.GaussianBlur(small, (5, 5), 0)
    sigma_bg = max(1.0, min(14.0, 1.4826 * float(np.median(np.abs(small - sm_blur)))))

    # 2-pass robust 2D quadratic illumination surface [1, x, y, x^2, xy, y^2] on inner subsampled grid
    # (cancels BOTH linear oblique ramps AND radial condenser bright hotspots on 40x brightfield/oblique!)
    ys_all = np.linspace(-1.0, 1.0, work_h, dtype=np.float32)
    xs_all = np.linspace(-1.0, 1.0, work_w, dtype=np.float32)
    step_sub = 8
    sub = small[iy0:iy1:step_sub, ix0:ix1:step_sub]
    if sub.size >= 18:
        ys_s = ys_all[iy0:iy1:step_sub]
        xs_s = xs_all[ix0:ix1:step_sub]
        gx_s, gy_s = np.meshgrid(xs_s, ys_s)
        x_r = gx_s.ravel()
        y_r = gy_s.ravel()
        a_mat = np.column_stack([
            np.ones(sub.size, dtype=np.float32),
            x_r,
            y_r,
            x_r * x_r,
            x_r * y_r,
            y_r * y_r,
        ])
        b_vec = sub.ravel()
        valid_p1 = (b_vec >= max(12.0, 0.22 * bg_med)) if bg_med >= 80.0 else np.ones(b_vec.size, dtype=bool)
        if int(np.count_nonzero(valid_p1)) < max(18, int(0.25 * b_vec.size)):
            valid_p1 = np.ones(b_vec.size, dtype=bool)
        coef, _, _, _ = np.linalg.lstsq(a_mat[valid_p1], b_vec[valid_p1], rcond=None)
        res = b_vec - (a_mat @ coef)
        mad = float(np.median(np.abs(res[valid_p1])))
        inliers = valid_p1 & (np.abs(res) <= max(10.0, 2.8 * max(mad, sigma_bg)))
        inlier_frac = float(np.count_nonzero(inliers)) / float(max(1, b_vec.size))
        if inlier_frac >= 0.45 and int(np.count_nonzero(inliers)) >= 18:
            coef, _, _, _ = np.linalg.lstsq(a_mat[inliers], b_vec[inliers], rcond=None)
            res_in = b_vec[inliers] - (a_mat[inliers] @ coef)
            inlier_mad = float(np.median(np.abs(res_in)))
            if inlier_mad <= max(8.0, 2.5 * sigma_bg):
                xx = xs_all[None, :]
                yy = ys_all[:, None]
                bg_plane = (
                    coef[0]
                    + coef[1] * xx
                    + coef[2] * yy
                    + coef[3] * (xx * xx)
                    + coef[4] * (xx * yy)
                    + coef[5] * (yy * yy)
                )
            else:
                bg_plane = np.full_like(small, bg_med)
        else:
            bg_plane = np.full_like(small, bg_med)
    else:
        bg_plane = np.full_like(small, bg_med)

    # Lighting-normalized DoG focus (sigma=1.0 vs 3.5) with light 3% border trim
    bx = max(2, int(work_w * 0.03))
    by = max(2, int(work_h * 0.03))
    roi_s = small[by : work_h - by, bx : work_w - bx] if (work_w > 16 and work_h > 16) else small
    g_fine = cv2.GaussianBlur(roi_s, (0, 0), 1.0)
    g_coarse = cv2.GaussianBlur(roi_s, (0, 0), 3.5)
    dog = np.abs(g_fine - g_coarse)
    dog_p995 = float(np.percentile(dog, 99.5))
    dog_med = float(np.median(dog))
    dog_q25 = float(np.percentile(dog, 25))
    bg_noise = min(dog_med, dog_q25 * 1.6)
    noise_floor = max(2.5 * bg_noise, 0.75)
    dog_e = float(np.mean(dog * dog))
    denom_luma = max(20.0, bg_med, float(np.mean(roi_s)))
    dog_norm_p995 = max(0.0, dog_p995 - noise_floor) / denom_luma
    dog_norm_e = max(0.0, dog_e - (2.5 * bg_noise) ** 2) / (denom_luma * denom_luma)
    sharp_norm = float(450.0 * dog_norm_p995 + 10000.0 * dog_norm_e)

    # Adaptive contrast & dark-core connected-component segmentation relative to bg_plane / bg_med
    diff_signed = bg_plane - small  # Positive where pixel is darker than local water background
    abs_diff = np.abs(diff_signed)
    contrast_thr = max(10.0, 0.08 * max(bg_med, 40.0), 4.0 * sigma_bg)
    dark_thr = max(16.0, 0.14 * max(bg_med, 40.0), 5.0 * sigma_bg)
    if bg_med >= 80.0:
        # Brightfield / oblique mode: real organisms absorb light (darker than quadratic illumination dome),
        # never treat a smooth bright condenser hotspot (diff_signed < 0) as an organism!
        contrast_mask = (diff_signed > contrast_thr).astype(np.uint8)
        dark_mask = (diff_signed > dark_thr).astype(np.uint8)
    else:
        # Darkfield / oblique low-bg mode: dense organism body scatters strongly or absorbs dark core
        contrast_mask = (abs_diff > contrast_thr).astype(np.uint8)
        core_thr_df = max(18.0, 0.35 * max(bg_med, 30.0), 5.5 * sigma_bg)
        dark_mask = ((diff_signed > max(12.0, 4.0 * sigma_bg)) | ((-diff_signed) > core_thr_df)).astype(np.uint8)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    contrast_clean = cv2.morphologyEx(contrast_mask, cv2.MORPH_OPEN, k_open)
    contrast_clean = cv2.morphologyEx(contrast_clean, cv2.MORPH_CLOSE, k_close)

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(contrast_clean, connectivity=8)
    min_work_speck = max(12, int(round(350.0 / max(1.0, scale_area))))
    max_work_area = 0.55 * work_total_px

    best: Optional[tuple[float, float, float, float, float]] = None
    best_rank = -1.0
    for i in range(1, n_lbl):
        area_w = int(stats[i, cv2.CC_STAT_AREA])
        if area_w < min_work_speck or area_w > max_work_area:
            continue
        lx = int(stats[i, cv2.CC_STAT_LEFT])
        ly = int(stats[i, cv2.CC_STAT_TOP])
        lw = int(stats[i, cv2.CC_STAT_WIDTH])
        lh = int(stats[i, cv2.CC_STAT_HEIGHT])
        edges_touched = (
            int(lx <= 1)
            + int(ly <= 1)
            + int((lx + lw) >= work_w - 1)
            + int((ly + lh) >= work_h - 1)
        )
        # Reject encircling eyepiece/condenser/turret vignette borders touching >=3 frame edges
        if edges_touched >= 3 and area_w >= 0.22 * work_total_px:
            continue
        comp_mask = labels == i
        dark_in_comp = (dark_mask > 0) & comp_mask
        dark_w = int(np.count_nonzero(dark_in_comp))
        area_full = area_w * scale_area
        dark_full = dark_w * scale_area
        rank = dark_full * 2.0 + area_full
        if rank > best_rank:
            best_rank = rank
            if dark_w >= 20:
                ys_d, xs_d = np.nonzero(dark_in_comp)
                cx_w = float(np.mean(xs_d))
                cy_w = float(np.mean(ys_d))
            else:
                cx_w = float(centroids[i, 0])
                cy_w = float(centroids[i, 1])
            span_px = math.hypot(lw * scale_x, lh * scale_y)
            best = (area_full, dark_full, span_px, cx_w / float(work_w), cy_w / float(work_h))

    if best is None:
        full_area_px = 0.0
        full_dark_px = 0.0
        span_px = 0.0
        cx_n = 0.5
        cy_n = 0.5
    else:
        full_area_px, full_dark_px, span_px, cx_n, cy_n = best

    full_area_i = int(round(full_area_px))
    full_dark_i = int(round(full_dark_px))
    has_macro_target = bool(
        full_dark_i >= int(min_dark_px)
        and full_area_i >= int(min_area_px)
        and sharp_norm >= float(min_sharp_norm)
    )
    return {
        "sharp_norm": round(sharp_norm, 2),
        "full_area_px": full_area_i,
        "full_dark_px": full_dark_i,
        "span_px": round(float(span_px), 1),
        "cx_n": round(float(np.clip(cx_n, 0.0, 1.0)), 4),
        "cy_n": round(float(np.clip(cy_n, 0.0, 1.0)), 4),
        "bg_med": round(bg_med, 2),
        "has_macro_target": has_macro_target,
    }


def compute_signed_defocus_cue(
    bgr: np.ndarray,
    bbox: Optional[tuple[int, int, int, int]] = None,
) -> float:
    """Compute a signed optical defocus cue from longitudinal chromatic sharpness asymmetry (R vs B).

    Because microscope objectives focus red and blue wavelengths at slightly different Z heights,
    (sharp_R - sharp_B) / (sharp_R + sharp_B) flips sign cleanly above vs below true focus.
    When calibrated across any focus peak, this predicts whether +Z or -Z improves focus BEFORE moving!
    """
    h, w = bgr.shape[:2]
    if bbox is not None:
        x, y, bw, bh = bbox
        pad = 12
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        roi = bgr[y0:y1, x0:x1]
    else:
        roi = bgr[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
        return 0.0
    if roi.shape[1] > 320:
        roi = cv2.resize(roi, (320, max(8, int(round(roi.shape[0] * 320 / roi.shape[1])))), interpolation=cv2.INTER_AREA)

    b_ch, _g_ch, r_ch = cv2.split(roi)
    rx = cv2.Sobel(r_ch, cv2.CV_32F, 1, 0, ksize=3)
    ry = cv2.Sobel(r_ch, cv2.CV_32F, 0, 1, ksize=3)
    bx = cv2.Sobel(b_ch, cv2.CV_32F, 1, 0, ksize=3)
    by = cv2.Sobel(b_ch, cv2.CV_32F, 0, 1, ksize=3)

    # Focus on top 5% sharpest gradient pixels so background brightfield doesn't dilute the R/B signal
    rg = (rx * rx + ry * ry).ravel()
    bg = (bx * bx + by * by).ravel()
    k = max(8, int(len(rg) * 0.05))
    top_idx = np.argpartition(rg + bg, -k)[-k:]
    sharp_r = float(np.mean(rg[top_idx]))
    sharp_b = float(np.mean(bg[top_idx]))
    denom = sharp_r + sharp_b + 1e-3
    return float((sharp_r - sharp_b) / denom)


def extract_focus_peaks(
    samples: list[tuple[float, float]],
    min_sep_deg: float = 40.0,
    max_peaks: int = 6,
) -> list[dict]:
    """Identify distinct focal planes (e.g. bottom glass, mid-channel specimens, top glass)
    from a list of (z_deg, sharpness) fly-through sweep samples."""
    if len(samples) < 5:
        if not samples:
            return []
        best_z, best_s = max(samples, key=lambda p: p[1])
        return [{"z_deg": round(best_z, 2), "sharpness": round(best_s, 1)}]

    pts = sorted(samples, key=lambda p: p[0])
    zs = np.array([p[0] for p in pts], dtype=np.float64)
    ss = np.array([p[1] for p in pts], dtype=np.float64)

    # Resample onto a fine uniform grid (<= 4 deg step) so narrow 10x/40x microbe planes never smear flat!
    z_min, z_max = float(zs[0]), float(zs[-1])
    if (z_max - z_min) < 2.0:
        idx = int(np.argmax(ss))
        return [{"z_deg": round(float(zs[idx]), 2), "sharpness": round(float(ss[idx]), 1)}]

    grid_step = max(1.5, min(4.0, (z_max - z_min) / 280.0))
    grid_z = np.arange(z_min, z_max + grid_step * 0.5, grid_step)
    grid_s = np.interp(grid_z, zs, ss)
    if len(grid_s) >= 3:
        smooth = np.convolve(np.pad(grid_s, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
    else:
        smooth = grid_s

    baseline = float(np.percentile(smooth, 25))
    peak_max = float(np.max(smooth))
    global_span = max(1.0, peak_max - baseline)
    # Local prominence so every sharp slide/microbe plane shows up cleanly even next to stronger planes
    half_win = max(3, int(round(max(min_sep_deg, 55.0) / grid_step)))

    # Local maxima (including endpoints if strictly higher than immediate neighbor)
    candidates: list[tuple[float, float]] = []
    n = len(smooth)
    for i in range(n):
        left_ok = (i == 0) or (smooth[i] >= smooth[i - 1])
        right_ok = (i == n - 1) or (smooth[i] >= smooth[i + 1])
        strict = (i > 0 and smooth[i] > smooth[i - 1]) or (i < n - 1 and smooth[i] > smooth[i + 1])
        if not (left_ok and right_ok and strict):
            continue
        w0, w1 = max(0, i - half_win), min(n, i + half_win + 1)
        local_floor = float(np.min(smooth[w0:w1]))
        local_prom = float(smooth[i]) - local_floor
        if smooth[i] >= baseline + 0.12 * global_span or local_prom >= max(12.0, 0.12 * max(baseline, 1.0)):
            candidates.append((float(grid_z[i]), float(smooth[i])))

    if not candidates:
        idx = int(np.argmax(smooth))
        candidates = [(float(grid_z[idx]), float(smooth[idx]))]

    # Greedy non-maximum suppression separated by min_sep_deg
    candidates.sort(key=lambda c: c[1], reverse=True)
    selected: list[dict] = []
    for cz, cs in candidates:
        if all(abs(cz - p["z_deg"]) >= min_sep_deg for p in selected):
            selected.append({"z_deg": round(cz, 2), "sharpness": round(cs, 1)})
            if len(selected) >= max_peaks:
                break
    return selected


class ZFocusChaser:
    """Backlash-compensated, zero-oscillation ROI Tenengrad focus chaser.

    Follows descending/ascending microbes in Z while eliminating gear-backlash limit cycles:
      - Requires consecutive defocus frames (drop_streak >= 3) before probing so shot noise never triggers jitter.
      - Uses signed chromatic defocus cue (`signed_dir_hint`) to step the RIGHT direction first.
      - Applies calibrated mechanical Z-backlash take-up (`z_backlash_deg` ~11 deg on 10x) on direction reversals
        so gear teeth actually engage on the very first reversal instead of spinning inside deadzone!
      - Enters a converged settle hold (`settle_hold_s = 1.6s`) after peaking so Z holds 0.0 deg oscillation once sharp.
    """

    def __init__(
        self,
        probe_deg_10x: float = 2.0,
        probe_deg_40x: float = 0.85,
        probe_deg_4x: float = 7.5,
        drop_ratio: float = 0.82,
        min_probe_interval_s: float = 0.42,
        z_backlash_deg: float = 5.0,
        settle_hold_s: float = 1.6,
    ) -> None:
        self.probe_deg_10x = probe_deg_10x
        self.probe_deg_40x = probe_deg_40x
        self.probe_deg_4x = probe_deg_4x
        self.drop_ratio = drop_ratio
        self.min_probe_interval_s = min_probe_interval_s
        self.z_backlash_deg = z_backlash_deg
        self.settle_hold_s = settle_hold_s

        self._direction: int = 1
        self._last_cmd_dir: int = 0
        self.last_was_reversal: bool = False
        self._last_focus: float = 0.0
        self._peak_focus: float = 0.0
        self._vz_deg_s: float = 0.0
        self._last_probe_mono: float = 0.0
        self._settle_until_mono: float = 0.0
        self._probing: bool = False
        self._pre_probe_focus: float = 0.0
        self._probe_best_focus: float = 0.0
        self._drop_streak: int = 0
        self._soft_steps_same_dir: int = 0
        self._non_improve_streak: int = 0
        self.trend_symbol: str = "●"

    def reset(self) -> None:
        self._direction = 1
        self._last_cmd_dir = 0
        self.last_was_reversal = False
        self._last_focus = 0.0
        self._peak_focus = 0.0
        self._vz_deg_s = 0.0
        self._last_probe_mono = 0.0
        self._settle_until_mono = 0.0
        self._probing = False
        self._pre_probe_focus = 0.0
        self._probe_best_focus = 0.0
        self._drop_streak = 0
        self._soft_steps_same_dir = 0
        self._non_improve_streak = 0
        self.trend_symbol = "●"

    def _probe_step_for_objective(self, objective: str) -> float:
        if objective == "4x":
            return self.probe_deg_4x
        if objective == "40x":
            return self.probe_deg_40x
        if objective == "100x":
            return max(0.4, self.probe_deg_40x * 0.6)
        return self.probe_deg_10x

    def _with_backlash(self, direction: int, step_deg: float, objective: str) -> float:
        """Add calibrated mechanical backlash take-up ONLY when reversing Z direction.

        Physical Z-gear deadzone (`z_backlash_deg` ~5.0 deg) is mechanical and identical across
        objectives, so high-mag reversals MUST take up the full ~0.9x deadzone (never 0.45x,
        which spins inside the deadzone and causes one-way backlash ratcheting off focus!).
        """
        eff = abs(step_deg)
        is_rev = self._last_cmd_dir != 0 and direction != self._last_cmd_dir
        self.last_was_reversal = bool(is_rev)
        if is_rev:
            bl_scale = 0.90 if objective in ("40x", "100x") else 0.85
            eff += self.z_backlash_deg * bl_scale
        self._last_cmd_dir = direction
        return float(direction * eff)

    def step(
        self,
        focus_score: float,
        objective: str,
        dt: float,
        signed_dir_hint: int = 0,
        target_sharp: float = 650.0,
        dive_boost: float = 1.0,
    ) -> float:
        """Compute backlash-compensated incremental Z command (deg) with soft-acquisition seek & settle hold."""
        now = time.monotonic()
        self.last_was_reversal = False
        probe_deg = self._probe_step_for_objective(objective) * max(0.5, min(3.5, float(dive_boost)))
        self._peak_focus = max(self._peak_focus * 0.9985, focus_score)

        # Track peak focus observed across the entire probe window so a single 1-frame rotational flicker
        # NEVER causes a false wrong-way reversal after a probe already improved focus (fixes Iter 20 -8.78deg plunge!)
        if self._probing:
            self._probe_best_focus = max(self._probe_best_focus, focus_score)

        # Evaluate outcome of previous probe step after optics settle
        if self._probing and (now - self._last_probe_mono) >= self.min_probe_interval_s:
            self._probing = False
            eval_focus = max(focus_score, self._probe_best_focus)
            self._probe_best_focus = 0.0
            delta_f = eval_focus - self._pre_probe_focus
            rel_gain = delta_f / max(80.0, self._pre_probe_focus)
            if rel_gain >= 0.04 or (self._pre_probe_focus < 50.0 and eval_focus >= self._pre_probe_focus + 25.0):
                # Moving in _direction clearly improved focus — reinforce Z velocity estimate smoothly
                inst_vz = self._direction * (probe_deg / max(0.25, now - self._last_probe_mono))
                self._vz_deg_s = 0.60 * self._vz_deg_s + 0.40 * inst_vz
                self.trend_symbol = "▲" if self._direction > 0 else "▼"
                self._drop_streak = 0
                self._soft_steps_same_dir = 0
                self._non_improve_streak = 0
            elif rel_gain <= -0.05:
                # Focus worsened — reverse cleanly across backlash back onto the peak, then HOLD settled!
                self._direction *= -1
                self._vz_deg_s = 0.0
                self._last_probe_mono = now
                self._drop_streak = 0
                self._soft_steps_same_dir = 0
                self._non_improve_streak += 1
                if self._peak_focus >= target_sharp * 0.80 or (objective in ("40x", "100x") and self._non_improve_streak >= 2):
                    # We already found a sharp peak (or hit 2 consecutive bad steps on high-mag) -> return across backlash & HOLD settled!
                    self.trend_symbol = "●"
                    self._settle_until_mono = now + (self.settle_hold_s * (1.8 if objective in ("40x", "100x") else 1.0))
                    self._non_improve_streak = 0
                    return self._with_backlash(self._direction, probe_deg * 1.10, objective)
                # Still soft -> reverse across backlash and continue seeking the true sharp plane!
                self.trend_symbol = "▲" if self._direction > 0 else "▼"
                self._probing = True
                self._pre_probe_focus = focus_score
                self._probe_best_focus = 0.0
                return self._with_backlash(self._direction, probe_deg * 1.35, objective)
            else:
                self._non_improve_streak += 1
                if focus_score < target_sharp * 0.80 and not (objective in ("40x", "100x") and self._non_improve_streak >= 3):
                    # Still soft with flat gradient: try up to 2 steps one way, then flip across backlash!
                    self._soft_steps_same_dir += 1
                    if self._soft_steps_same_dir >= 2:
                        self._direction *= -1
                        self._soft_steps_same_dir = 0
                    self._probing = True
                    self._pre_probe_focus = focus_score
                    self._probe_best_focus = 0.0
                    self._last_probe_mono = now
                    self.trend_symbol = "▲" if self._direction > 0 else "▼"
                    return self._with_backlash(self._direction, probe_deg * 1.35, objective)
                # Sharp & flat/converged peak (or 40x exhausted flat walk) -> lock settled with zero oscillation!
                self._vz_deg_s = 0.0
                self.trend_symbol = "●"
                self._settle_until_mono = now + (self.settle_hold_s * (1.8 if objective in ("40x", "100x") else 1.0))
                self._drop_streak = 0
                self._non_improve_streak = 0
                return 0.0

        # Respect converged settle hold unless focus crashes catastrophically (<55% of peak)
        if now < self._settle_until_mono and focus_score >= max(target_sharp * 0.60, self._peak_focus * 0.55):
            self._vz_deg_s = 0.0
            self.trend_symbol = "●"
            return 0.0

        # Trigger seek ONLY when organism genuinely softens (never chase normal +-40% darkfield cilia flicker
        # on an already crisp F=2,000-6,000 swimmer, which caused wrong-way Z jumps & FOCUS/ZOOM hijacks!)
        already_razor_sharp = (focus_score >= max(target_sharp * 2.4, 1650.0)) and (focus_score >= self._peak_focus * 0.28)
        needs_focus = (not already_razor_sharp) and (
            (focus_score < self._peak_focus * self.drop_ratio) or (focus_score < target_sharp * 0.80)
        )
        if needs_focus:
            self._drop_streak += 1
        else:
            self._drop_streak = 0

        if not self._probing and self._drop_streak >= 3:
            if (now - self._last_probe_mono) >= self.min_probe_interval_s:
                if signed_dir_hint in (-1, 1) and self._soft_steps_same_dir == 0:
                    self._direction = int(signed_dir_hint)
                self._probing = True
                self._pre_probe_focus = focus_score
                self._probe_best_focus = 0.0
                self._last_probe_mono = now
                self._drop_streak = 0
                step_mult = 1.45 if focus_score < target_sharp * 0.65 else 1.0
                self.trend_symbol = "▲" if self._direction > 0 else "▼"
                return self._with_backlash(self._direction, probe_deg * step_mult, objective)

        # Gentle decaying feed-forward only when actively climbing (stops cleanly at 0 when settled)
        self._vz_deg_s *= 0.85
        self._last_focus = focus_score
        if abs(self._vz_deg_s) < 0.35:
            self.trend_symbol = "●"
            return 0.0
        return float(np.clip(self._vz_deg_s * dt, -probe_deg * 0.45, probe_deg * 0.45))


@dataclass
class VisionEvent:
    timestamp: str
    level: str
    message: str

    def to_dict(self) -> dict:
        return {"timestamp": self.timestamp, "level": self.level, "message": self.message}


MISSION_PRESETS: dict[str, dict] = {
    "habitat": {
        "label": "Habitat Watch",
        "target_pref": "groups",
        "z_strategy": "habitat_planes",
        "search_pace": "linger",
        "min_size_um": 12.0,
        "max_chase_s": 55.0,
        "camp_xy": True,
    },
    "balanced": {
        "label": "Balanced",
        "target_pref": "balanced",
        "z_strategy": "dive_oof",
        "search_pace": "balanced",
        "min_size_um": 10.0,
        "max_chase_s": 65.0,
        "camp_xy": False,
    },
    "macro_hunter": {
        "label": "Big & Fast",
        "target_pref": "big_fast",
        "z_strategy": "dive_oof",
        "search_pace": "rapid",
        "min_size_um": 24.0,
        "max_chase_s": 80.0,
        "camp_xy": False,
    },
    "group_action": {
        "label": "Group Action",
        "target_pref": "groups",
        "z_strategy": "hold_plane",
        "search_pace": "linger",
        "min_size_um": 10.0,
        "max_chase_s": 95.0,
        "camp_xy": False,
    },
    "species_hunter": {
        "label": "Species Hunter",
        "target_pref": "diversity",
        "z_strategy": "cycle_planes",
        "search_pace": "rapid",
        "min_size_um": 12.0,
        "max_chase_s": 38.0,
        "camp_xy": False,
    },
    "z_layer_patrol": {
        "label": "Z-Layer Patrol",
        "target_pref": "balanced",
        "z_strategy": "cycle_planes",
        "search_pace": "balanced",
        "min_size_um": 12.0,
        "max_chase_s": 55.0,
        "camp_xy": False,
    },
    "cinema_follow": {
        "label": "Cinema Smooth Follow",
        "target_pref": "diversity",
        "z_strategy": "hold_plane",
        "search_pace": "linger",
        "min_size_um": 18.0,
        "max_chase_s": 38.0,
        "camp_xy": False,
    },
    "macro_40x": {
        "label": "40× Macro Close-Up",
        "target_pref": "big_fast",
        "z_strategy": "habitat_planes",
        "search_pace": "balanced",
        "min_size_um": 10.5,
        "max_chase_s": 48.0,
        "camp_xy": False,
    },
}


class AutonomyController:
    """Orchestrates real-time microbe detection, XYZ visual servoing, Z-focus chasing,
    encounter recording, automated camera-to-stage calibration, and AI agent observation."""

    def __init__(
        self,
        camera: CameraController,
        stage: DynamixelStageController,
        relay: SHUR01AController,
        catalog: Optional[EncounterCatalog] = None,
    ) -> None:
        self.camera = camera
        self.stage = stage
        self.relay = relay
        self.catalog = catalog or EncounterCatalog()
        self.recorder = EncounterRecorder(self.catalog)
        self.tracker = MicrobeTracker()
        # Hardware Z backlash was mechanically eliminated -> gentle 0.85 deg micro-dither (<=1/4 DOF!)
        # with 0.0 deg extra backlash kick & exact 1-step rollback prevents Z from EVER blinding a sharp chase!
        self.z_chaser = ZFocusChaser(
            probe_deg_10x=0.85,
            z_backlash_deg=0.0,
            min_probe_interval_s=0.35,
            settle_hold_s=1.8,
        )
        self.diversity = SpeciesDiversityTracker()

        self._lock = threading.RLock()
        self._mode: VisionMode = "off"
        self._auto_state: str = "IDLE"  # IDLE | PATROL | CHASE | REPLENISH | CALIBRATING
        self._auto_record: bool = True
        self._overlay_enabled: bool = True
        self._contrast_enhance: bool = True
        self._look_mode: str = "brightfield"  # raw | brightfield | dic | rheinberg
        self._zoom_setting: str = "1.0"       # 1.0 | 1.5 | 2.0 | 2.5 | auto
        self._zoom_curr: float = 1.0
        self._zoom_cx: float = 0.5
        self._zoom_cy: float = 0.5
        self._last_frame_w: int = 1280
        self._last_record_block: dict[str, Any] = {}
        self._last_frame_h: int = 720
        self._last_view_rect: tuple[int, int, int, int] = (0, 0, 1280, 720)
        self._mission: dict = dict(MISSION_PRESETS["balanced"])
        self._mission["preset"] = "balanced"
        self._scanner: Any = None
        self._idle_flush_timeout_s: float = 1320.0  # 22 min default when longrun disabled
        self._flush_duration_s: float = 7.5
        self._longrun: dict[str, Any] = {
            "enabled": False,
            "pump_pulse_s": 6.0,
            "pump_idle_min": 75.0,
            "pump_max_per_day": 12,
            "thermal_pause_c": 55.0,
            "thermal_resume_c": 48.0,
            "auto_map_enabled": True,
            "auto_map_interval_h": 24.0,
            "auto_prune_enabled": True,
            "auto_prune_max_q": 40.0,
            "auto_prune_interval_h": 12.0,
            "min_free_disk_gb": 15.0,
            "self_tune_enabled": True,
            "self_tune_interval_h": 6.0,
            "target_objective": "10x",
            "target_look_mode": "darkfield",
            "target_preset": "habitat",
        }
        self._longrun_state: dict[str, Any] = {
            "last_auto_map_ts": 0.0,
            "last_auto_prune_ts": 0.0,
            "last_self_tune_ts": 0.0,
            "recent_self_tune_actions": [],
        }
        # 2-week thermal, disk, bus recovery & anti-redundancy telemetry
        self._thermal_pause_active: bool = False
        self._thermal_paused_mono: float = 0.0
        self._thermal_last_temp_c: Optional[float] = None
        self._thermal_pause_count: int = 0
        self._low_disk_guard_active: bool = False
        self._last_disk_health: dict[str, Any] = {}
        self._last_disk_check_mono: float = 0.0
        self._bus_offline_paused: bool = False
        self._bus_degraded_since_mono: float = 0.0
        self._last_bus_reconnect_mono: float = 0.0
        self._bus_reconnect_attempts: int = 0
        self._last_safety_poll_mono: float = 0.0
        self._last_longrun_maint_mono: float = time.monotonic()
        self._longrun_maint_busy: bool = False
        self._recent_spot_captures: list[tuple[float, float, float, str, float]] = []
        self._health_log_path = Path(self.catalog.encounters_dir).parent / "longrun_health.jsonl"
        self._prefs_path = Path(self.catalog.encounters_dir).parent / "vision_prefs.json"
        self._load_vision_prefs()
        self._z_chase_enabled: bool = True
        self._slide_tilt_ab: Optional[tuple[float, float]] = None
        self._z_tilt_anchor_xy: Optional[tuple[float, float]] = None

        # Smooth dual-zone cinema + high-rate predictive fast-swimmer pursuit visual servoing
        # Empirically measured on 10x: X ~246 px/deg @1080p (1.42° backlash), Y ~232 px/deg @1080p (1.11° backlash)
        self._kp_xy: float = 0.62
        self._kd_xy: float = 0.04
        self._ff_vel_s: float = 0.18
        self._deadband_px: float = 34.0
        self._max_step_deg: float = 0.95
        self._y_gear_scale: float = 1.0  # Empirically 1:1 matched with X (~214 vs 185 px/deg @1280)
        # Empirically verified sweet-spot dynamic backlash at vel=13 (Iter 18-20):
        # X=1.18 deg, Y=0.88 deg (eliminates #309's 0.55s Y reversal stall without Iter 12's 1.45 deg overshoot!)
        self._xy_backlash_deg: dict[str, float] = {"X": 1.18, "Y": 0.88}
        self._xy_slide_pos: dict[str, Optional[float]] = {"X": None, "Y": None}
        self._committed_slide_target: dict[str, Optional[float]] = {"X": None, "Y": None}
        self._axis_settle_mono: dict[str, float] = {"X": 0.0, "Y": 0.0}
        self._axis_last_moving_mono: dict[str, float] = {"X": 0.0, "Y": 0.0}
        self._axis_last_rev_mono: dict[str, float] = {"X": 0.0, "Y": 0.0}
        self._xy_settle_after_move_mono: float = 0.0
        self._xy_pos_history: deque[tuple[float, float, float, float, float]] = deque(maxlen=36)  # (mono, mx, my, sx, sy)
        self._last_xy_dir: dict[str, int] = {"X": 0, "Y": 0}
        self._last_xy_moving_mono: float = 0.0
        self._sluggish_since_mono: float = 0.0
        self._user_locked_init_spd_um: float = 0.0
        self._locked_init_spd_um: float = 0.0
        self._locked_acq_mono: float = 0.0
        self._servo_interval_s: float = 0.40
        self._smooth_cmd: dict[str, float] = {"X": 0.0, "Y": 0.0, "Z": 0.0}
        self._prev_err_xy: tuple[float, float] = (0.0, 0.0)
        self._last_locked_snapshot: Optional[dict] = None
        self._exit_reacquire_until: float = 0.0
        self._exit_reacquire_hint: Optional[dict] = None
        self._user_locked_id: Optional[int] = None
        self._user_locked_mono: float = 0.0

        # Patrol / post-pump rapid re-search / replenish settings
        self._max_chase_s: float = 90.0
        self._last_clip_saved_mono: float = time.monotonic()
        self._patrol_waypoints: list[tuple[float, float]] = []
        self._patrol_waypoint_z_hints: dict[tuple[float, float], float] = {}
        self._patrol_waypoint_z_hint_native: set[tuple[float, float]] = set()
        self._patrol_xy_bounds: tuple[Optional[float], Optional[float], Optional[float], Optional[float]] = (None, None, None, None)
        self._patrol_idx: int = 0
        self._last_patrol_step_mono: float = 0.0
        self._patrol_anchor_z: Optional[float] = None
        self._patrol_anchor_xy: Optional[tuple[float, float]] = None
        self._patrol_blur_streak: int = 0
        # Dual-plane (Upper Coverglass + Lower Slide Floor) per-stop focus-pull patrol state:
        # Serpentine pattern: Upper -> focus pull -> dwell/camp -> Lower -> focus pull -> dwell/camp -> hop XY -> Lower -> Upper ...
        self._patrol_upper_z: Optional[float] = None
        self._patrol_lower_z: Optional[float] = None
        self._patrol_channel_sep_deg: Optional[float] = None
        self._patrol_last_focus_ok: bool = True
        self._patrol_no_upper_below: bool = False
        self._patrol_empty_lower_streak: int = 0
        self._patrol_skip_empty_lower: bool = False
        self._patrol_sharp_pts: list[tuple[float, float]] = []
        self._patrol_upper_plane_pts: list[tuple[float, float, float]] = []
        self._patrol_lower_plane_pts: list[tuple[float, float, float]] = []
        self._patrol_ceil_clipped_pts: list[tuple[float, float]] = []
        self._patrol_ceil_clip_streak: int = 0
        self._patrol_current_hint_z10: Optional[float] = None
        self._patrol_hint_z_bias_upper: Optional[float] = None
        self._patrol_hint_z_bias_lower: Optional[float] = None
        self._patrol_current_hint_z_native: Optional[float] = None
        self._patrol_hint_z_bias_native_upper: Optional[float] = None
        self._patrol_active_surface: str = "upper"
        self._pending_hotspot_snap: Optional[dict[str, Any]] = None
        self._patrol_planes_checked_here: int = 0
        self._patrol_focus_pulled_here: bool = False
        self._patrol_shadow_probed_here: bool = False
        self._oof_shadow_info: dict[str, Any] = {"detected": False}
        self._patrol_pull_inflight: bool = False
        self._patrol_surface_arrived_mono: float = 0.0
        self._last_target_seen_mono: float = time.monotonic()
        self._prev_pump_running: bool = False
        self._post_pump_settle_until: float = 0.0
        self._post_pump_search_active: bool = False
        self._post_chase_settle_until: float = 0.0
        self._clip_locked_zoom: float = 1.0
        self._clip_locked_cx: float = 0.5
        self._clip_locked_cy: float = 0.5
        self._active_clip_taxon: tuple[str, float] = ("", 0.0)
        self._active_clip_rare: bool = False
        self._active_clip_rare_reason: str = ""
        self._rare_follow_override: bool = False
        # Habitat Watch (AOI camping) + Dramatic Large-Organism Arrival detector state
        self._parked_bg_small: Optional[np.ndarray] = None
        self._parked_bg_frames: int = 0
        self._aoi_info: dict = {"score": 0.0, "is_rich": False, "clump_pct": 0.0, "structure_sharp": 0.0, "active_n": 0}
        self._dramatic_event: dict = {"active": False, "changed_pct": 0.0, "max_blob_pct": 0.0, "sharpness": 0.0, "bbox": None}
        self._dramatic_rec_active: bool = False
        self._manual_direct_rec: bool = False
        self._dramatic_quiet_since: float = 0.0
        self._last_dramatic_clip_mono: float = 0.0
        self._habitat_outro_until: float = 0.0
        self._camp_started_mono: float = 0.0
        self._camp_cooldown_until: float = 0.0
        self._camp_completed_here: bool = False
        self._camp_plane_idx: int = 0
        self._camp_last_z_step_mono: float = 0.0
        self._camp_last_activity_mono: float = 0.0
        self._camp_last_mover_mono: float = 0.0
        self._last_z_moving_mono: float = 0.0
        self._rec_last_motile_mono: float = 0.0

        # Live tracking snapshot
        self._locked_id: Optional[int] = None
        self._chase_started_mono: float = 0.0
        self._tracks: list[TrackedMicrobe] = []
        self._frame_metrics: dict = {}
        self._last_cmd_deg: dict[str, float] = {"X": 0.0, "Y": 0.0, "Z": 0.0}
        self._last_servo_mono: float = 0.0
        self._vision_fps: float = 0.0
        self._last_vision_tick_mono: float = 0.0
        self._calibrating: bool = False
        self._focus_busy: bool = False
        self._dive_track_id: Optional[int] = None
        self._focus_peaks: list[dict] = []
        self._focus_peak_idx: int = -1
        self._z_profile: list[list[float]] = []  # Downsampled [[z_deg, sharpness], ...] for interactive Z-Column UI
        self._last_focus_time_s: float = 0.0
        self._hold_focus_enabled: bool = False
        self._hold_focus_stop = threading.Event()
        self._hold_focus_thread: Optional[threading.Thread] = None
        self._hold_focus_sharpness: float = 0.0
        self._hold_focus_state: str = "OFF"  # OFF | LOCKED | PROBE | CLIMB+ | CLIMB- | TILT
        # Measured optical fine-focus gear backlash on Z (~12 deg between +Z and -Z flanks at 10x).
        # Unidirectional +Z pre-approach eliminates hysteresis so +Z and -Z always converge to the exact same peak!
        self._z_backlash_deg: float = 5.0  # Measured 40x bidirectional Z backlash (5.0 deg after hardware upgrade)
        self._tilt_samples: deque[tuple[float, float, float]] = deque(maxlen=16)  # (x_deg, y_deg, z_deg)
        self._tilt_slope: tuple[float, float] = (0.0, 0.0)  # (dZ/dX, dZ/dY) deg/deg
        # Self-calibrating signed defocus memory (R-B longitudinal chromatic asymmetry)
        self._defocus_cue_slope: int = 0   # +1 if cue rises with +Z, -1 if cue falls with +Z, 0 uncalibrated
        self._defocus_cue_zero: float = 0.0
        self._signed_z_pred: str = "?"     # "+Z" | "-Z" | "0" | "?"
        self._last_band_learn_mono: float = 0.0
        self._last_bio_rezero_check_mono: float = 0.0
        self._last_bio_rezero_shift_mono: float = 0.0
        self._high_mag_soft_since_mono: float = 0.0
        self._high_mag_last_auto_qf_mono: float = 0.0
        self._high_mag_peak_scene_sharp: float = 0.0
        self._high_mag_peak_xy: Optional[tuple[float, float]] = None
        self._ai_control_active: bool = False
        self._ai_control_task: str = ""
        self._user_roi: Optional[dict] = None  # {"bbox": [x,y,w,h], "label": str, "template": np.ndarray, "sharpness": float}
        self._agent_directive: dict = {
            "prefer_moving": True,
            "hold_current_target": False,
            "note": "",
        }

        self._events: deque[VisionEvent] = deque(maxlen=40)
        self._subscribers: set[Callable[[], None]] = set()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self.camera.set_overlay_renderer(self._render_overlay_hook)
        if hasattr(self.camera, "set_exposure_profile"):
            self.camera.set_exposure_profile("darkfield" if (self._contrast_enhance and self._look_mode == "darkfield") else "auto")

    def subscribe(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._subscribers.add(callback)

    def unsubscribe(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._subscribers.discard(callback)

    def _notify(self) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb()
            except Exception:
                pass

    def _log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._events.appendleft(VisionEvent(timestamp=ts, level=level, message=message))

    # ------------------------------------------------------------------
    # Lifecycle & Mode Control
    # ------------------------------------------------------------------
    def set_slide_tilt_plane(self, slope_x: float, slope_y: float) -> None:
        """Store physical slide Z(X,Y) = slope_x*X + slope_y*Y + c gradient for mobile-tracking Z feed-forward."""
        ax = float(slope_x)
        ay = float(slope_y)
        if abs(ax) <= 2.2 and abs(ay) <= 1.2:
            with self._lock:
                self._slide_tilt_ab = (ax, ay)
                self._z_tilt_anchor_xy = None

    def set_mode(
        self,
        mode: VisionMode,
        auto_record: Optional[bool] = None,
        z_chase_enabled: Optional[bool] = None,
        overlay_enabled: Optional[bool] = None,
    ) -> dict:
        with self._lock:
            if auto_record is not None:
                self._auto_record = bool(auto_record)
                if not self._auto_record and self.recorder.is_recording:
                    self._finish_auto_recording()
            if z_chase_enabled is not None:
                self._z_chase_enabled = bool(z_chase_enabled)
            if overlay_enabled is not None:
                self._overlay_enabled = bool(overlay_enabled)

            prev = self._mode
            self._mode = mode
            pursuit_now = mode in ("track_live", "autonomous")
            pursuit_prev = prev in ("track_live", "autonomous")
            if mode == "off":
                self._auto_state = "IDLE"
                self._locked_id = None
                self._user_locked_id = None
                self._tracks = []
                self._finish_auto_recording()
                self._stop_worker_locked()
                if pursuit_prev and hasattr(self.stage, "set_pursuit_profiles"):
                    self.stage.set_pursuit_profiles(False)
                self._log("info", "Vision engine stopped")
                return self.get_status()

            if prev == "off":
                self.tracker.reset()
                self.z_chaser.reset()
            if pursuit_now != pursuit_prev and hasattr(self.stage, "set_pursuit_profiles"):
                self.stage.set_pursuit_profiles(pursuit_now, vel_xy=13, acc_xy=16)
            if mode == "observe":
                self._user_locked_id = None
            now_m = time.monotonic()
            self._auto_state = "PATROL" if mode == "autonomous" else "OBSERVE"
            self._last_target_seen_mono = now_m
            if mode == "autonomous":
                # Pull sharp focus on the current surface right away, then check both Upper & Lower planes at every XY stop!
                self._last_patrol_step_mono = now_m
                self._patrol_surface_arrived_mono = now_m
                self._patrol_blur_streak = 0
                self._patrol_planes_checked_here = 0
                self._patrol_focus_pulled_here = False
                self._patrol_pull_inflight = False
                pos_snap = self.stage.get_positions_snapshot()
                if pos_snap.get("Z") is not None:
                    z_start_f = float(pos_snap["Z"])
                    self._patrol_anchor_z = z_start_f
                    cal_st = self.stage.get_calibration()
                    obj_st = str(cal_st.get("active_objective", "10x")).strip().lower()
                    z_up_st = int(cal_st.get("z_up_sign", 1))
                    cg_st = getattr(self.stage, "z_crash_ceiling_deg", None) or cal_st.get("objectives", {}).get(obj_st, {}).get("z_ceiling_deg")
                    near_lower_floor = bool(
                        obj_st == "40x"
                        and cg_st is not None
                        and ((float(cg_st) - z_start_f) * (1.0 if z_up_st >= 0 else -1.0)) <= 42.0
                    )
                    if self._patrol_upper_z is None and self._patrol_lower_z is None:
                        # Default to "upper" unless we have actually verified a separate upper coverglass ~135 deg below;
                        # prevents mislabeling a Z-drifted upper coverglass (e.g. -2166 deg) as "lower" and plunging -135 deg into air!
                        self._patrol_active_surface = "upper"
                        self._patrol_upper_z = z_start_f
                    elif self._patrol_upper_z is not None and self._patrol_lower_z is not None:
                        self._patrol_active_surface = (
                            "upper"
                            if abs(z_start_f - self._patrol_upper_z) <= abs(z_start_f - self._patrol_lower_z)
                            else "lower"
                        )
                if pos_snap.get("X") is not None and pos_snap.get("Y") is not None:
                    self._patrol_anchor_xy = (float(pos_snap["X"]), float(pos_snap["Y"]))
            self._build_patrol_grid_locked()
            self._ensure_worker_locked()
            self._log("ok", f"Vision mode → {mode} (auto_record={self._auto_record}, z_chase={self._z_chase_enabled})")
        self._notify()
        return self.get_status()

    def _active_vision_profile(self) -> dict[str, float | int]:
        obj_name = self.stage.get_calibration().get("active_objective", "10x")
        return get_objective_vision_profile(obj_name)

    def _finish_auto_recording(self) -> Optional[dict]:
        """Stop an active auto-recorded encounter clip non-blockingly and auto-discard poor junk."""
        if not self.recorder.is_recording:
            return None
        obj_prof = self._active_vision_profile()
        tx_lbl, tx_conf = self._active_clip_taxon
        self._active_clip_taxon = ("", 0.0)
        self._active_clip_rare = False
        self._active_clip_rare_reason = ""

        def _on_saved(saved_enc: dict) -> None:
            self._last_clip_saved_mono = time.monotonic()
            saved_lbl = str(saved_enc.get("taxon_label") or tx_lbl or "Micro-Organism")
            try:
                pos_s = self.stage.get_positions_snapshot()
                if pos_s.get("X") is not None and pos_s.get("Y") is not None:
                    self.record_spot_capture(
                        float(pos_s["X"]),
                        float(pos_s["Y"]),
                        saved_lbl,
                        float(saved_enc.get("equiv_diam_um") or 0.0),
                        now_mono=self._last_clip_saved_mono,
                    )
            except Exception:
                pass
            if tx_lbl:
                try:
                    if saved_enc.get("taxon_label") in (None, "", "Unclassified"):
                        self.catalog.annotate_encounter(saved_enc["id"], taxon_label=tx_lbl, taxon_confidence=tx_conf)
                    self.diversity.record_saved_clip(tx_lbl)
                except Exception:
                    pass
            try:
                self._log(
                    "ok",
                    f"Finalized HERO candidate {saved_enc['id']} ({saved_enc.get('duration_s', 0):.1f}s · S:{saved_enc.get('smoothness_score', 100):.0f} · F:{saved_enc.get('peak_focus', 0):.0f} · {','.join(saved_enc.get('behavior_tags') or [])})",
                )
            except Exception:
                pass

        obj_name = self.stage.get_calibration().get("active_objective", "10x")
        is_1080p_df_10x = (self._last_frame_w >= 1600 and obj_name == "10x" and self._look_mode == "darkfield")
        # Hardware EXP=-7.0 darkfield: require crisp resolved organisms (F>=3,000 peak, >=1,650 med —
        # matching F=5,900-13,000 sharp specimens and blocking F=1,800 soft bokeh smears!).
        min_peak_f = 1800.0 if is_1080p_df_10x else float(obj_prof.get("clip_keep_peak", 1350.0))
        min_med_f = 1050.0 if is_1080p_df_10x else float(obj_prof.get("clip_keep_med", 900.0))
        min_dur_s = 2.0 if bool(self._mission.get("camp_xy", False)) else 3.2
        def _on_discarded(disc_d: dict) -> None:
            try:
                self._log("info", f"Async discarded clip {disc_d.get('id')}: {disc_d.get('reason', 'low quality')}")
            except Exception:
                pass

        res = self.recorder.stop(
            discard_if_poor=True,
            min_duration_s=min_dur_s,
            min_peak_focus=min_peak_f,
            min_med_focus=min_med_f,
            async_finalize=True,
            on_complete=_on_saved,
            auto_stabilize=True,
            on_discard=_on_discarded,
        )
        if not res:
            return None
        if res.get("discarded"):
            self._log("info", f"Discarded clip {res['id']}: {res.get('reason', 'low quality')}")
        else:
            self._log(
                "ok",
                f"Saved clip {res['id']} ({res.get('duration_s', 0):.1f}s · {tx_lbl or 'Microbe'} · F:{res.get('peak_focus', 0):.0f} · Q:{res.get('quality_score', 0):.0f})",
            )
        return res

    def lock_target(self, track_id: Optional[int]) -> dict:
        with self._lock:
            if track_id is None:
                self._locked_id = None
                self._user_locked_id = None
                self.z_chaser.reset()
                self._finish_auto_recording()
                self._log("info", "Unlocked target")
            else:
                self._locked_id = int(track_id)
                self._user_locked_id = int(track_id)
                self._user_locked_mono = time.monotonic()
                self._chase_started_mono = self._user_locked_mono
                self.z_chaser.reset()
                self._log("ok", f"Locked onto microbe track #{track_id}")
        return self.get_status()

    def set_agent_directive(
        self,
        hold_current_target: Optional[bool] = None,
        skip_current: bool = False,
        note: Optional[str] = None,
        taxon_label: Optional[str] = None,
        behavior_tags: Optional[list[str]] = None,
    ) -> dict:
        with self._lock:
            if hold_current_target is not None:
                self._agent_directive["hold_current_target"] = bool(hold_current_target)
            if note is not None:
                self._agent_directive["note"] = note
            if skip_current:
                self._locked_id = None
                self.recorder.stop()
                self._log("info", "Agent directive: skipped current target")
            active_enc = self.recorder.active_encounter_id
            if active_enc and (taxon_label is not None or behavior_tags is not None or note is not None):
                self.catalog.annotate_encounter(
                    active_enc,
                    taxon_label=taxon_label,
                    behavior_tags=behavior_tags,
                    agent_notes=note,
                )
        return self.get_status()

    def _load_vision_prefs(self) -> None:
        try:
            if self._prefs_path.exists():
                data = json.loads(self._prefs_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if "contrast_enhance" in data:
                        self._contrast_enhance = bool(data["contrast_enhance"])
                    if "overlay_enabled" in data:
                        self._overlay_enabled = bool(data["overlay_enabled"])
                    if data.get("look_mode") in ("raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"):
                        self._look_mode = str(data["look_mode"])
                        self._contrast_enhance = self._look_mode != "raw"
                    if str(data.get("digital_zoom", "")) in ("1.0", "1.5", "2.0", "2.5", "auto"):
                        self._zoom_setting = str(data["digital_zoom"])
                    if isinstance(data.get("mission"), dict):
                        m = data["mission"]
                        for k in ("preset", "target_pref", "z_strategy", "search_pace"):
                            if isinstance(m.get(k), str):
                                self._mission[k] = m[k]
                        if isinstance(m.get("min_size_um"), (int, float)):
                            self._mission["min_size_um"] = float(np.clip(m["min_size_um"], 4.0, 150.0))
                        if isinstance(m.get("max_chase_s"), (int, float)):
                            self._mission["max_chase_s"] = float(np.clip(m["max_chase_s"], 15.0, 240.0))
                            self._max_chase_s = self._mission["max_chase_s"]
                    if isinstance(data.get("longrun"), dict):
                        self._merge_longrun_dict_locked(data["longrun"])
                    if isinstance(data.get("longrun_state"), dict):
                        ls = data["longrun_state"]
                        for tk in ("last_auto_map_ts", "last_auto_prune_ts", "last_self_tune_ts"):
                            if isinstance(ls.get(tk), (int, float)):
                                self._longrun_state[tk] = float(ls[tk])
                        if isinstance(ls.get("recent_self_tune_actions"), list):
                            self._longrun_state["recent_self_tune_actions"] = list(ls["recent_self_tune_actions"])[-12:]
                    self._apply_longrun_policy_locked()
        except Exception:
            pass

    def _save_vision_prefs_locked(self) -> None:
        try:
            self._prefs_path.parent.mkdir(parents=True, exist_ok=True)
            self._prefs_path.write_text(
                json.dumps(
                    {
                        "contrast_enhance": self._contrast_enhance,
                        "overlay_enabled": self._overlay_enabled,
                        "look_mode": self._look_mode,
                        "digital_zoom": self._zoom_setting,
                        "mission": self._mission,
                        "longrun": self._longrun,
                        "longrun_state": self._longrun_state,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def attach_scanner(self, scanner: Any) -> None:
        """Attach the SlideMosaicScanner instance for scheduled 24h long-run auto-mapping."""
        with self._lock:
            self._scanner = scanner

    def _merge_longrun_dict_locked(self, updates: dict[str, Any]) -> None:
        if "enabled" in updates and updates["enabled"] is not None:
            self._longrun["enabled"] = bool(updates["enabled"])
        float_bounds: dict[str, tuple[float, float]] = {
            "pump_pulse_s": (0.5, 9.5),
            "pump_idle_min": (15.0, 360.0),
            "thermal_pause_c": (45.0, 68.0),
            "thermal_resume_c": (35.0, 58.0),
            "auto_map_interval_h": (4.0, 168.0),
            "auto_prune_max_q": (10.0, 70.0),
            "auto_prune_interval_h": (2.0, 72.0),
            "min_free_disk_gb": (2.0, 200.0),
            "self_tune_interval_h": (1.0, 48.0),
        }
        for fk, (lo, hi) in float_bounds.items():
            if fk in updates and updates[fk] is not None:
                self._longrun[fk] = round(float(np.clip(float(updates[fk]), lo, hi)), 2)
        if float(self._longrun["thermal_resume_c"]) >= float(self._longrun["thermal_pause_c"]) - 2.0:
            self._longrun["thermal_resume_c"] = round(float(self._longrun["thermal_pause_c"]) - 5.0, 2)
        if "pump_max_per_day" in updates and updates["pump_max_per_day"] is not None:
            self._longrun["pump_max_per_day"] = max(0, min(24, int(updates["pump_max_per_day"])))
        for bk in ("auto_map_enabled", "auto_prune_enabled", "self_tune_enabled"):
            if bk in updates and updates[bk] is not None:
                self._longrun[bk] = bool(updates[bk])
        if isinstance(updates.get("target_objective"), str) and updates["target_objective"].strip() in ("4x", "10x", "40x", "100x"):
            self._longrun["target_objective"] = updates["target_objective"].strip()
        if isinstance(updates.get("target_look_mode"), str) and updates["target_look_mode"].strip() in ("raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"):
            self._longrun["target_look_mode"] = updates["target_look_mode"].strip()
        if isinstance(updates.get("target_preset"), str) and updates["target_preset"].strip() in MISSION_PRESETS:
            self._longrun["target_preset"] = updates["target_preset"].strip()

    def _apply_longrun_policy_locked(self) -> None:
        if bool(self._longrun.get("enabled")):
            self._flush_duration_s = float(np.clip(float(self._longrun.get("pump_pulse_s", 6.0)), 0.5, 9.5))
            self._idle_flush_timeout_s = float(np.clip(float(self._longrun.get("pump_idle_min", 75.0)) * 60.0, 900.0, 21600.0))
            if hasattr(self.relay, "set_max_clears_per_day"):
                try:
                    self.relay.set_max_clears_per_day(int(self._longrun.get("pump_max_per_day", 12)))
                except Exception:
                    pass
        else:
            self._flush_duration_s = 7.5
            self._idle_flush_timeout_s = 1320.0

    def configure_longrun(self, **kwargs: Any) -> dict:
        """Update and persist 2-week unsupervised safeguards & operational parameters."""
        clean = {k: v for k, v in kwargs.items() if v is not None}
        with self._lock:
            self._merge_longrun_dict_locked(clean)
            self._apply_longrun_policy_locked()
            self._save_vision_prefs_locked()
            self._log(
                "ok",
                f"Long-run config -> enabled:{self._longrun['enabled']} · pump:{self._longrun['pump_pulse_s']}s/{self._longrun['pump_idle_min']:.0f}m/{self._longrun['pump_max_per_day']}/day · thermal:{self._longrun['thermal_pause_c']:.0f}/{self._longrun['thermal_resume_c']:.0f}C",
            )
        return self.get_longrun_status()

    def get_longrun_status(self) -> dict:
        """Return full long-run safeguard configuration, live health guards, and scheduler timestamps."""
        with self._lock:
            cfg = dict(self._longrun)
            ls = {
                "last_auto_map_at": (
                    datetime.fromtimestamp(self._longrun_state["last_auto_map_ts"]).isoformat(timespec="seconds")
                    if self._longrun_state.get("last_auto_map_ts", 0.0) > 0.0
                    else None
                ),
                "last_auto_prune_at": (
                    datetime.fromtimestamp(self._longrun_state["last_auto_prune_ts"]).isoformat(timespec="seconds")
                    if self._longrun_state.get("last_auto_prune_ts", 0.0) > 0.0
                    else None
                ),
                "last_self_tune_at": (
                    datetime.fromtimestamp(self._longrun_state["last_self_tune_ts"]).isoformat(timespec="seconds")
                    if self._longrun_state.get("last_self_tune_ts", 0.0) > 0.0
                    else None
                ),
                "recent_self_tune_actions": list(self._longrun_state.get("recent_self_tune_actions") or []),
            }
            thermal = {
                "paused": bool(self._thermal_pause_active),
                "last_max_temp_c": self._thermal_last_temp_c,
                "pause_c": float(cfg["thermal_pause_c"]),
                "resume_c": float(cfg["thermal_resume_c"]),
                "pause_count": int(self._thermal_pause_count),
            }
            bus = {
                "degraded": bool(self._bus_offline_paused),
                "reconnect_attempts": int(self._bus_reconnect_attempts),
            }
            disk = dict(self._last_disk_health)
        if not disk and hasattr(self.catalog, "get_disk_health"):
            try:
                disk = self.catalog.get_disk_health(min_free_gb=float(cfg.get("min_free_disk_gb", 15.0)))
            except Exception:
                disk = {"low_disk_guard_active": bool(self._low_disk_guard_active)}
        try:
            pump_st = self.relay.get_status()
        except Exception:
            pump_st = {}
        return {
            "config": cfg,
            "thermal_guard": thermal,
            "disk_health": disk,
            "bus_recovery": bus,
            "pump_daily": {
                "clears_last_hour": pump_st.get("clears_last_hour"),
                "max_clears_per_hour": pump_st.get("max_clears_per_hour"),
                "clears_last_24h": pump_st.get("clears_last_24h"),
                "max_clears_per_day": pump_st.get("max_clears_per_day"),
            },
            **ls,
        }

    def check_thermal_guard(self, stage_st: Mapping[str, Any], *, now_mono: Optional[float] = None) -> bool:
        """Pause XY patrol/torque above thermal_pause_c (default 55C) until cooled <= thermal_resume_c (48C) + 120s."""
        now_m = float(now_mono if now_mono is not None else time.monotonic())
        temps = [
            float(a.get("temp_c"))
            for a in (stage_st.get("axes") or [])
            if isinstance(a, Mapping) and a.get("online") and a.get("temp_c") is not None
        ]
        max_t = float(max(temps)) if temps else stage_st.get("max_temp_c")
        if max_t is not None:
            max_t = float(max_t)
        with self._lock:
            self._thermal_last_temp_c = max_t
            pause_c = float(self._longrun.get("thermal_pause_c", 55.0))
            resume_c = float(self._longrun.get("thermal_resume_c", 48.0))
            currently_paused = self._thermal_pause_active
            paused_since = self._thermal_paused_mono

        if (not currently_paused) and (max_t is not None) and (max_t >= pause_c):
            try:
                if self.recorder.is_recording:
                    self._finish_auto_recording()
            except Exception:
                pass
            if hasattr(self.stage, "set_torque"):
                for ax_n in ("X", "Y"):
                    try:
                        self.stage.set_torque(ax_n, False)
                    except Exception:
                        pass
            with self._lock:
                self._thermal_pause_active = True
                self._thermal_paused_mono = now_m
                self._thermal_pause_count += 1
                self._locked_id = None
                self._auto_state = "THERMAL-COOL"
            self._log("warn", f"Thermal governor PAUSED: servo {max_t:.0f}C >= {pause_c:.0f}C — cooling XY motors")
            return True

        if currently_paused:
            can_resume = (
                (max_t is not None)
                and (max_t <= resume_c)
                and ((now_m - paused_since) >= 120.0)
            )
            if can_resume:
                if hasattr(self.stage, "set_torque"):
                    for ax_n in ("X", "Y"):
                        try:
                            self.stage.set_torque(ax_n, True)
                        except Exception:
                            pass
                with self._lock:
                    self._thermal_pause_active = False
                    if self._auto_state == "THERMAL-COOL":
                        self._auto_state = "PATROL" if self._mode == "autonomous" else "OBSERVE"
                self._log("ok", f"Thermal governor RESUMED: servo {max_t:.0f}C <= {resume_c:.0f}C")
                return False
            with self._lock:
                self._auto_state = "THERMAL-COOL"
            return True
        return False

    def record_spot_capture(
        self,
        x_deg: float,
        y_deg: float,
        taxon_label: str,
        diam_um: float,
        *,
        now_mono: Optional[float] = None,
    ) -> None:
        now_m = float(now_mono if now_mono is not None else time.monotonic())
        coarse = normalize_taxon_key(taxon_label)
        with self._lock:
            self._recent_spot_captures = [
                entry for entry in self._recent_spot_captures if (now_m - entry[0]) <= 1800.0
            ]
            self._recent_spot_captures.append((now_m, float(x_deg), float(y_deg), coarse, float(diam_um)))

    def is_redundant_spot_capture(
        self,
        x_deg: float,
        y_deg: float,
        taxon_label: str,
        diam_um: float,
        *,
        is_rare: bool = False,
        org_count: int = 1,
        now_mono: Optional[float] = None,
    ) -> bool:
        """Throttle repetitive solo captures of the same common taxon within 8 deg XY / 30 min."""
        if is_rare or int(org_count) >= 2:
            return False
        now_m = float(now_mono if now_mono is not None else time.monotonic())
        coarse = normalize_taxon_key(taxon_label)
        with self._lock:
            self._recent_spot_captures = [
                entry for entry in self._recent_spot_captures if (now_m - entry[0]) <= 1800.0
            ]
            matches = [
                d_prev
                for (ts_p, px_p, py_p, tx_p, d_prev) in self._recent_spot_captures
                if tx_p == coarse and math.hypot(px_p - float(x_deg), py_p - float(y_deg)) <= 8.0
            ]
        if len(matches) >= 2 and float(diam_um) < 1.35 * max(0.1, max(matches)):
            return True
        return False

    def read_longrun_history(self, limit: int = 48) -> list[dict]:
        p = self._health_log_path
        if not p.exists():
            return []
        try:
            lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            out: list[dict] = []
            for ln in reversed(lines):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
                if len(out) >= max(1, min(200, int(limit))):
                    break
            return out
        except Exception:
            return []

    @staticmethod
    def _is_scanner_running(scanner: Any) -> bool:
        if scanner is None:
            return False
        attr = getattr(scanner, "is_running", False)
        try:
            return bool(attr()) if callable(attr) else bool(attr)
        except Exception:
            return False

    def run_longrun_maintenance_step(
        self,
        *,
        now_wall: Optional[float] = None,
        stage_st: Optional[Mapping[str, Any]] = None,
        cam_st: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run periodic unattended long-run maintenance (auto-prune, daily 10x map, bounded self-tune)."""
        with self._lock:
            if not self._longrun.get("enabled"):
                return {"enabled": False}
            if self._longrun_maint_busy:
                return {"busy": True}
            self._longrun_maint_busy = True
        try:
            return self._run_longrun_maintenance_step_impl(
                now_wall=now_wall,
                stage_st=stage_st,
                cam_st=cam_st,
            )
        finally:
            with self._lock:
                self._longrun_maint_busy = False

    def _run_longrun_maintenance_step_impl(
        self,
        *,
        now_wall: Optional[float] = None,
        stage_st: Optional[Mapping[str, Any]] = None,
        cam_st: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        wall_t = float(now_wall if now_wall is not None else time.time())
        actions: dict[str, Any] = {}
        with self._lock:
            cfg = dict(self._longrun)
            if not cfg.get("enabled"):
                return {"enabled": False}
            scanner = self._scanner
            last_prune_ts = float(self._longrun_state.get("last_auto_prune_ts", 0.0))
            last_map_ts = float(self._longrun_state.get("last_auto_map_ts", 0.0))
            last_tune_ts = float(self._longrun_state.get("last_self_tune_ts", 0.0))

        # 1. Disk health refresh + unattended low-Q (<40) auto-prune every interval
        try:
            if hasattr(self.catalog, "get_disk_health"):
                disk = self.catalog.get_disk_health(min_free_gb=float(cfg.get("min_free_disk_gb", 15.0)))
                with self._lock:
                    self._last_disk_health = disk
                    self._low_disk_guard_active = bool(disk.get("low_disk_guard_active"))
        except Exception:
            disk = {}

        prune_due = bool(cfg.get("auto_prune_enabled")) and (
            (wall_t - last_prune_ts) >= float(cfg.get("auto_prune_interval_h", 12.0)) * 3600.0
        )
        if prune_due and hasattr(self.catalog, "prune_unattended_low_quality"):
            try:
                res_p = self.catalog.prune_unattended_low_quality(
                    max_quality=float(cfg.get("auto_prune_max_q", 40.0)),
                    min_age_hours=6.0,
                )
                actions["prune"] = res_p
                with self._lock:
                    self._longrun_state["last_auto_prune_ts"] = wall_t
                    self._save_vision_prefs_locked()
                if int(res_p.get("deleted_count", 0)) > 0:
                    self._log(
                        "info",
                        f"Long-run auto-prune: removed {res_p['deleted_count']} low-Q clips ({res_p.get('freed_mb', 0):.1f} MB freed)",
                    )
            except Exception as exc:
                self._log("warn", f"Long-run auto-prune skipped: {exc}")

        # 2. Periodic daily slide scan (only when hardware idle, healthy, and at target_objective)
        map_due = bool(cfg.get("auto_map_enabled")) and (
            (wall_t - last_map_ts) >= float(cfg.get("auto_map_interval_h", 24.0)) * 3600.0
        )
        if map_due and scanner is not None:
            st_cur = dict(stage_st) if stage_st is not None else self.stage.get_status()
            cam_cur = dict(cam_st) if cam_st is not None else self.camera.get_status()
            obj_now = str((st_cur.get("calibration") or {}).get("active_objective") or "").strip().lower()
            can_scan = (
                not self._is_scanner_running(scanner)
                and not self.recorder.is_recording
                and not self._focus_busy
                and not self._thermal_pause_active
                and not self._low_disk_guard_active
                and bool(st_cur.get("connected"))
                and int(st_cur.get("online_count", 0)) == 3
                and bool(cam_cur.get("streaming"))
                and obj_now == str(cfg.get("target_objective", "10x")).strip().lower()
            )
            if can_scan:
                try:
                    if str(cfg.get("target_objective", "10x")).strip().lower() == "10x" and self.relay.get_status().get("connected"):
                        # Keep patrol settled before mapping
                        pass
                    scanner.start_scan(
                        cols=7,
                        rows=5,
                        overlap=0.25,
                        autofocus_mode="tilt3",
                        scope="full_slide",
                        look_mode=str(cfg.get("target_look_mode", "darkfield")),
                    )
                    actions["auto_map_started"] = True
                    with self._lock:
                        self._longrun_state["last_auto_map_ts"] = wall_t
                        self._save_vision_prefs_locked()
                    self._log("ok", f"Long-run scheduled 24h {obj_now} darkfield mosaic scan started (7x5)")

                    def _wait_scan_hotspots() -> None:
                        deadline = time.monotonic() + 900.0
                        while time.monotonic() < deadline and not self._stop_event.is_set():
                            time.sleep(5.0)
                            if not self._is_scanner_running(scanner):
                                try:
                                    with self._lock:
                                        if self.stage.get_status().get("connected"):
                                            self._build_patrol_grid_locked()
                                    self._log("ok", "Long-run daily scan finished -> refreshed patrol hotspots")
                                except Exception:
                                    pass
                                return

                    threading.Thread(target=_wait_scan_hotspots, name="autoscope-longrun-scan-wait", daemon=True).start()
                except Exception as exc:
                    self._log("warn", f"Long-run scheduled map skipped: {exc}")

        # 3. Bounded 6h health digest & safe self-tuning
        tune_due = bool(cfg.get("self_tune_enabled")) and (
            (wall_t - last_tune_ts) >= float(cfg.get("self_tune_interval_h", 6.0)) * 3600.0
        )
        if tune_due:
            st_cur = dict(stage_st) if stage_st is not None else self.stage.get_status()
            cam_cur = dict(cam_st) if cam_st is not None else self.camera.get_status()
            pump_cur = self.relay.get_status() if hasattr(self.relay, "get_status") else {}
            audit_recs = []
            try:
                audit_recs = self.recorder.read_clip_audit(limit=30)
            except Exception:
                audit_recs = []
            cutoff_iso = datetime.fromtimestamp(wall_t - 6.0 * 3600.0).isoformat(timespec="seconds")
            recent_recs = [r for r in audit_recs if str(r.get("ts") or "") >= cutoff_iso]
            saved_n = sum(1 for r in recent_recs if not r.get("discarded"))
            blurry_n = sum(
                1 for r in recent_recs
                if r.get("discarded") and any(k in str(r.get("reason") or "").lower() for k in ("soft", "blur", "focus"))
            )
            tune_action = "steady"
            if len(recent_recs) >= 8 and (blurry_n / float(len(recent_recs))) >= 0.40:
                with self._lock:
                    self._patrol_focus_pulled_here = False
                tune_action = "refresh_local_focus"
            elif saved_n == 0 and bool(cam_cur.get("streaming")) and int(st_cur.get("online_count", 0)) == 3:
                with self._lock:
                    cur_pace = self._mission.get("search_pace", "balanced")
                    new_pace = "linger" if cur_pace != "linger" else "balanced"
                    self._mission["search_pace"] = new_pace
                    if st_cur.get("connected"):
                        self._build_patrol_grid_locked()
                tune_action = f"rebalance_patrol_pace:{new_pace}"

            digest = {
                "ts": datetime.fromtimestamp(wall_t).isoformat(timespec="seconds"),
                "attempts_6h": len(recent_recs),
                "saved_6h": saved_n,
                "blurry_discards_6h": blurry_n,
                "max_temp_c": st_cur.get("max_temp_c"),
                "online_count": st_cur.get("online_count"),
                "pump_24h": pump_cur.get("clears_last_24h"),
                "free_gb": disk.get("free_gb"),
                "action": tune_action,
            }
            actions["self_tune"] = digest
            try:
                self._health_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._health_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(digest) + "\n")
            except Exception:
                pass
            with self._lock:
                self._longrun_state["last_self_tune_ts"] = wall_t
                hist = list(self._longrun_state.get("recent_self_tune_actions") or [])
                hist.append({"ts": digest["ts"], "action": tune_action})
                self._longrun_state["recent_self_tune_actions"] = hist[-12:]
                self._save_vision_prefs_locked()
            if tune_action != "steady":
                self._log("info", f"Long-run self-tune (6h): {tune_action} (saved={saved_n}, blurry={blurry_n})")

        return actions

    def set_mission(
        self,
        preset: Optional[str] = None,
        target_pref: Optional[str] = None,
        z_strategy: Optional[str] = None,
        search_pace: Optional[str] = None,
        min_size_um: Optional[float] = None,
        max_chase_s: Optional[float] = None,
        mode: Optional[VisionMode] = None,
        auto_record: Optional[bool] = None,
        z_chase_enabled: Optional[bool] = None,
        camp_xy: Optional[bool] = None,
        rare_follow_override: Optional[bool] = None,
    ) -> dict:
        """Configure live AI chase & search mission strategy (presets + granular target/Z/pace controls)."""
        with self._lock:
            if preset is not None and preset in MISSION_PRESETS:
                self._mission = dict(MISSION_PRESETS[preset])
                self._mission["preset"] = preset
                if preset == "macro_40x":
                    # True optical 40x magnification: keep native 1.0x 1080p framing (no digital crop upscaling!)
                    self._zoom_setting = "1.0"
            if target_pref in ("balanced", "big_fast", "groups", "diversity"):
                self._mission["target_pref"] = target_pref
                if preset is None:
                    self._mission["preset"] = "custom"
            if z_strategy in ("hold_plane", "dive_oof", "cycle_planes", "full_band", "habitat_planes"):
                self._mission["z_strategy"] = z_strategy
                if preset is None:
                    self._mission["preset"] = "custom"
            if search_pace in ("linger", "balanced", "rapid"):
                self._mission["search_pace"] = search_pace
                if preset is None:
                    self._mission["preset"] = "custom"
            if min_size_um is not None:
                self._mission["min_size_um"] = round(float(np.clip(min_size_um, 4.0, 150.0)), 1)
            if max_chase_s is not None:
                self._mission["max_chase_s"] = round(float(np.clip(max_chase_s, 15.0, 240.0)), 1)
            if camp_xy is not None:
                self._mission["camp_xy"] = bool(camp_xy)
                if preset is None:
                    self._mission["preset"] = "custom"
            if rare_follow_override is not None:
                self._rare_follow_override = bool(rare_follow_override)
            self._max_chase_s = float(self._mission.get("max_chase_s", 65.0))
            self._camp_started_mono = 0.0
            self._camp_completed_here = False
            self._camp_plane_idx = 0
            self._save_vision_prefs_locked()
            self._log(
                "ok",
                f"Mission -> {self._mission.get('preset')} (target:{self._mission['target_pref']} · Z:{self._mission['z_strategy']} · pace:{self._mission['search_pace']} · camp_xy:{bool(self._mission.get('camp_xy', False))})",
            )
        if mode is not None or auto_record is not None or z_chase_enabled is not None:
            return self.set_mode(
                mode or self._mode,
                auto_record=auto_record,
                z_chase_enabled=z_chase_enabled,
            )
        return self.get_status()

    def get_recording_budget(
        self,
        is_rare: bool,
        *,
        is_cinema_tripod: bool = False,
        is_cinema_follow: bool = False,
    ) -> dict[str, float | int]:
        """Compute recording max duration, idle/focus/border patience, and lost-track tolerance.

        Genuinely rare specimens receive an extended 28.0 s recording ceiling and +1.8 s extra
        idle & lost-track patience so brief pauses, feeding flexes, or edge dips never slice a
        rotifer or colonial alga clip short at 3-4 seconds.
        """
        max_dur_s = 26.0 if is_cinema_tripod else (24.0 if is_cinema_follow else STANDARD_MAX_RECORD_DURATION_S)
        soft_limit_f = 34 if is_cinema_tripod else (24 if is_cinema_follow else 10)
        soft_min_s = 6.5 if is_cinema_tripod else (7.0 if is_cinema_follow else 2.6)
        border_limit_f = 14 if is_cinema_tripod else (12 if is_cinema_follow else 6)
        idle_limit_f = 70 if is_cinema_tripod else (64 if is_cinema_follow else 46)
        idle_min_s = 7.0 if (is_cinema_tripod or is_cinema_follow) else 4.0
        idle_grace_s = float(idle_limit_f) / 20.0
        lost_track_grace_s = 0.8
        max_lock_misses_rec = 16
        max_lock_misses_idle = 10

        if is_rare:
            extra_frames = int(round(RARE_EXTRA_IDLE_GRACE_S * 20.0))  # +36 frames (+1.8 s @ 20 FPS)
            max_dur_s = max(max_dur_s, RARE_MAX_RECORD_DURATION_S)
            idle_grace_s = idle_grace_s + RARE_EXTRA_IDLE_GRACE_S
            lost_track_grace_s = lost_track_grace_s + RARE_EXTRA_IDLE_GRACE_S
            idle_limit_f = idle_limit_f + extra_frames
            idle_min_s = max(idle_min_s, 10.0)
            soft_limit_f = max(soft_limit_f, 42)
            soft_min_s = max(soft_min_s, 8.5)
            border_limit_f = max(border_limit_f, 28)
            max_lock_misses_rec = 36
            max_lock_misses_idle = 20

        return {
            "max_duration_s": round(float(max_dur_s), 2),
            "idle_grace_s": round(float(idle_grace_s), 2),
            "lost_track_grace_s": round(float(lost_track_grace_s), 2),
            "max_lock_misses_rec": int(max_lock_misses_rec),
            "max_lock_misses_idle": int(max_lock_misses_idle),
            "soft_limit_f": int(soft_limit_f),
            "soft_min_s": round(float(soft_min_s), 2),
            "border_limit_f": int(border_limit_f),
            "idle_limit_f": int(idle_limit_f),
            "idle_min_s": round(float(idle_min_s), 2),
        }

    def filter_macro_candidates(
        self,
        cands: list[TrackedMicrobe],
        *,
        objective: str,
        um_per_px: float,
        sharp_track_min: float,
        group_frame_um: float,
    ) -> list[TrackedMicrobe]:
        """Apply mission minimum-size filtering with strict 40x/100x Macro Close-Up gating.

        In `macro_40x` (or any 40x/100x mission with `min_size_um >= 14.0`), NEVER fall back to
        lone tiny 6-13 um nano-specks: require either `diam >= min_size_um` (true 10x-class macro
        organisms shown large at native 40x optical scale), a confirmed rare specimen, or a dense
        interacting swarm (>=3 sharp live peers with >=11 um lead) so AutoScope patrols briskly
        until it finds genuine high-detail macro subjects!
        """
        if not cands:
            return []
        m_min_um = float(self._mission.get("min_size_um", 10.0))
        is_strict_macro = bool(
            str(self._mission.get("preset") or "") == "macro_40x"
            or (str(objective or "").strip().lower() in ("40x", "100x") and m_min_um >= 10.5)
        )
        sized_cands: list[TrackedMicrobe] = []
        for t in cands:
            diam_um = 2.0 * math.sqrt(max(1.0, float(t.area_px)) / math.pi) * float(um_per_px)
            if diam_um >= m_min_um or is_rare_specimen(t, objective=objective, um_per_px=um_per_px)[0]:
                sized_cands.append(t)
                continue
            if is_strict_macro and diam_um >= 8.5:
                swarm_peers = sum(
                    1
                    for p in cands
                    if p.track_id != t.track_id
                    and p.focus_score >= sharp_track_min * 0.85
                    and (math.hypot(p.cx - t.cx, p.cy - t.cy) * um_per_px) <= group_frame_um
                )
                if swarm_peers >= 2:
                    sized_cands.append(t)
        if sized_cands:
            return sized_cands
        return [] if is_strict_macro else list(cands)

    def score_lock_candidate(
        self,
        cand: TrackedMicrobe,
        all_cands: list[TrackedMicrobe],
        *,
        um_per_px: float,
        objective: str,
        sharp_track_min: float,
        group_frame_um: float,
        hint: Optional[dict] = None,
        hint_active: bool = False,
    ) -> float:
        """Rank a candidate track for auto-lock, giving genuinely rare specimens a decisive priority boost."""
        m_pref = str(self._mission.get("target_pref", "balanced"))
        m_zstrat = str(self._mission.get("z_strategy", "dive_oof"))
        c_spd = cand.speed_px_s * um_per_px
        c_disp = cand.net_disp_px * um_per_px
        c_diam = 2.0 * math.sqrt(max(1.0, cand.area_px) / math.pi) * um_per_px
        motile_bonus = 140.0 if (c_spd >= 7.0 or c_disp >= 16.0) else (-80.0 if (c_spd < 3.0 and c_disp < 10.0) else 0.0)
        hint_bonus = 0.0
        if hint_active and hint is not None and c_spd >= 18.0:
            hvx, hvy = float(hint.get("vx", 0.0)), float(hint.get("vy", 0.0))
            hmag = math.hypot(hvx, hvy)
            cmag = math.hypot(cand.vx_px_s, cand.vy_px_s)
            if hmag > 5.0 and cmag > 5.0:
                cos_sim = (hvx * cand.vx_px_s + hvy * cand.vy_px_s) / (hmag * cmag)
                if cos_sim > 0.25:
                    hint_bonus = 240.0 * cos_sim
        novelty_pts = 0.0
        if cand.taxon_label and (c_spd >= 6.0 or c_disp >= 14.0):
            from app.vision.classifier import TaxonGuess
            novelty_pts = self.diversity.novelty_bonus(
                TaxonGuess(cand.taxon_label, cand.taxon_confidence, cand.taxon_group)
            )
        peers = sum(
            1 for p in all_cands
            if p.track_id != cand.track_id
            and p.focus_score >= sharp_track_min * 0.85
            and (math.hypot(p.cx - cand.cx, p.cy - cand.cy) * um_per_px) <= group_frame_um
            and ((p.speed_px_s * um_per_px) >= 5.0 or (p.net_disp_px * um_per_px) >= 10.0)
        )
        sharp_bonus = 25.0 if cand.focus_score >= sharp_track_min else 0.0

        rare_ok, rare_reason = is_rare_specimen(cand, objective=objective, um_per_px=um_per_px)
        giant_flyby_ok = is_sharp_giant_flyby(cand, objective=objective, um_per_px=um_per_px)
        rare_bonus = 0.0
        if rare_ok:
            rare_bonus = 320.0
            if any(k in rare_reason for k in ("rotifer", "pulsating", "predat", "colonial", "gonium", "pandorina", "stentor", "vorticella", "tardigrade")):
                rare_bonus += 60.0
            # Never penalize an anchored telescoping/feeding rare specimen with negative motile_bonus
            if motile_bonus < 0.0:
                motile_bonus = 60.0
        if giant_flyby_ok:
            rare_bonus += 250.0

        if m_pref == "big_fast":
            size_boost = c_diam * 4.2
            spd_boost = min(260.0, c_spd * 2.2)
            oof_ok = 40.0 if (m_zstrat == "dive_oof" and c_diam >= 22.0 and c_spd >= 15.0) else 0.0
            return cand.interest_score + motile_bonus + hint_bonus + size_boost + spd_boost + oof_ok + sharp_bonus + rare_bonus
        if m_pref == "groups":
            return cand.interest_score + motile_bonus + hint_bonus + sharp_bonus + peers * 85.0 + novelty_pts * 0.6 + rare_bonus
        if m_pref == "diversity":
            return cand.interest_score + motile_bonus + hint_bonus + novelty_pts * 2.4 + sharp_bonus + peers * 20.0 + rare_bonus
        return cand.interest_score + motile_bonus + hint_bonus + novelty_pts + sharp_bonus + peers * 35.0 + rare_bonus

    def pick_rare_preemption_candidate(
        self,
        locked: Optional[TrackedMicrobe],
        tracks: list[TrackedMicrobe],
        *,
        objective: str,
        um_per_px: float,
        sharp_track_min: float,
        group_frame_um: float,
        recent_recorded_tracks: Optional[dict[int, float]] = None,
        now_mono: float = 0.0,
    ) -> Optional[tuple[TrackedMicrobe, str]]:
        """If locked onto a common small organism and a sharp rare specimen enters view, return it for immediate lock-on."""
        if self._user_locked_id is not None or self._agent_directive.get("hold_current_target"):
            return None
        # Never abort an already-rare recording (instantaneous pulsation can momentarily dip while recording),
        # and enforce an 8 s anti-thrash cooldown between consecutive rare priority switches!
        if self.recorder.is_recording and getattr(self.recorder, "_is_rare_specimen", False):
            return None
        last_preempt = float(getattr(self, "_last_rare_preempt_mono", 0.0) or 0.0)
        if now_mono > 0.0 and last_preempt > 0.0 and (now_mono - last_preempt) < 8.0:
            return None
        if locked is not None:
            locked_rare, _ = is_rare_specimen(locked, objective=objective, um_per_px=um_per_px)
            if locked_rare:
                return None
        cooldowns = recent_recorded_tracks or {}
        rare_cands: list[tuple[TrackedMicrobe, str]] = []
        for tr in tracks:
            if locked is not None and tr.track_id == locked.track_id:
                continue
            if tr.misses != 0 or tr.hits < 5 or getattr(tr, "is_static_bg", False):
                continue
            if tr.focus_score < (sharp_track_min * 0.80):
                continue
            if now_mono > 0.0 and (now_mono - cooldowns.get(tr.track_id, -1e9)) < 15.0:
                continue
            is_r, reason = is_rare_specimen(tr, objective=objective, um_per_px=um_per_px)
            if is_r:
                # Never abort an actively recording swimmer for a near-stationary heuristic blob!
                if self.recorder.is_recording and reason != "pulsating_telescoping":
                    is_hm_p = str(objective or "").strip().lower() in ("40x", "100x")
                    tr_spd_p = float(tr.speed_px_s) * float(um_per_px)
                    tr_disp_p = float(tr.net_disp_px) * float(um_per_px)
                    if tr_spd_p < (4.0 if is_hm_p else 7.0) or tr_disp_p < (9.0 if is_hm_p else 16.0):
                        continue
                rare_cands.append((tr, reason))
        if not rare_cands:
            return None
        rare_tracks = [t for t, _ in rare_cands]
        best_pair = max(
            rare_cands,
            key=lambda pair: self.score_lock_candidate(
                pair[0],
                rare_tracks,
                um_per_px=um_per_px,
                objective=objective,
                sharp_track_min=sharp_track_min,
                group_frame_um=group_frame_um,
            ),
        )
        return best_pair

    def should_smooth_xy_follow_rare(
        self,
        track: TrackedMicrobe,
        frame_size: tuple[int, int],
        *,
        mode: Optional[str] = None,
        camp_xy: Optional[bool] = None,
        is_user_pin: bool = False,
        objective: Optional[str] = None,
        um_per_px: float = 0.65,
    ) -> tuple[bool, str]:
        """Allow smooth continuous XY following whenever a genuinely rare specimen drifts >24% from center.

        Respects explicit `camp_xy=True` in `track_live` unless `rare_follow_override=True` or user-pinned,
        while ALWAYS allowing smooth rare XY follow in `autonomous` mode or when `camp_xy=False` (incl. `cinema_follow`).
        """
        eff_mode = str(mode if mode is not None else self._mode)
        if eff_mode not in ("track_live", "autonomous", "track_dry_run"):
            return False, ""
        obj = str(objective or self.stage.get_calibration().get("active_objective", "10x"))
        is_rare, reason = is_rare_specimen(track, objective=obj, um_per_px=um_per_px)
        if not is_rare:
            return False, ""
        # Anchored telescoping specimens (snapping Vorticella / anchored feeding rotifer) must stay on
        # rock-steady tripod framing — NEVER chase an anchored/stationary target with XY stage moves!
        if reason == "pulsating_telescoping":
            return False, ""
        # On high-mag (40x/100x), verify the rare organism is genuinely swimming before overriding tripod lock!
        if obj in ("40x", "100x"):
            tr_spd = float(getattr(track, "speed_px_s", 0.0)) * float(um_per_px)
            tr_disp = float(getattr(track, "net_disp_px", 0.0)) * float(um_per_px)
            if tr_spd < 10.0 or tr_disp < 18.0:
                return False, ""
        eff_camp = bool(self._mission.get("camp_xy", False)) if camp_xy is None else bool(camp_xy)
        if eff_camp and eff_mode == "track_live" and (not is_user_pin) and (not self._rare_follow_override):
            return False, ""
        fw = max(1.0, float(frame_size[0]))
        fh = max(1.0, float(frame_size[1]))
        off_x = abs(float(track.cx) - fw * 0.5) / fw
        off_y = abs(float(track.cy) - fh * 0.5) / fh
        if max(off_x, off_y) > 0.24:
            return True, reason
        return False, ""

    @staticmethod
    def _downsample_z_profile(samples: list[tuple[float, float]], max_pts: int = 90) -> list[list[float]]:
        """Downsample sorted (z_deg, sharpness) sweep samples for the interactive Z-Column visualizer."""
        if not samples:
            return []
        pts = sorted(samples, key=lambda p: p[0])
        if len(pts) <= max_pts:
            return [[round(float(z), 1), round(float(s), 1)] for z, s in pts]
        idxs = np.linspace(0, len(pts) - 1, max_pts).round().astype(int)
        # Preserve local maxima inside each bin so sharp narrow biological peaks never flatten!
        out: list[list[float]] = []
        for k in range(len(idxs) - 1):
            a, b = int(idxs[k]), max(int(idxs[k]) + 1, int(idxs[k + 1]))
            best_z, best_s = max(pts[a:b], key=lambda p: p[1])
            out.append([round(float(best_z), 1), round(float(best_s), 1)])
        return out

    def set_contrast_enhance(self, enabled: bool) -> dict:
        """Toggle live optical enhancement on/off (syncs with look_mode)."""
        with self._lock:
            self._contrast_enhance = bool(enabled)
            if not enabled:
                self._look_mode = "raw"
            elif self._look_mode == "raw":
                self._look_mode = "brightfield"
            self._save_vision_prefs_locked()
            if hasattr(self.camera, "set_exposure_profile"):
                self.camera.set_exposure_profile("darkfield" if (self._contrast_enhance and self._look_mode == "darkfield") else "auto")
            self._log("info", f"Live Optical Look -> {self._look_mode.upper()}")
        return self.get_status()

    def set_optics_display(
        self,
        look_mode: Optional[str] = None,
        digital_zoom: Optional[str] = None,
    ) -> dict:
        """Update live Optical Look shader (raw | raw_wb | brightfield | darkfield | dic | rheinberg) and Digital Follow-Zoom."""
        with self._lock:
            if look_mode is not None:
                lm = str(look_mode).strip().lower()
                if lm in ("raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"):
                    self._look_mode = lm
                    self._contrast_enhance = lm != "raw"
            if digital_zoom is not None:
                dz = str(digital_zoom).strip().lower()
                if dz in ("1.0", "1.5", "2.0", "2.5", "auto"):
                    self._zoom_setting = dz
            self._save_vision_prefs_locked()
            if hasattr(self.camera, "set_exposure_profile"):
                self.camera.set_exposure_profile("darkfield" if (self._contrast_enhance and self._look_mode == "darkfield") else "auto")
            self._log("ok", f"Optics -> Look:{self._look_mode.upper()} | Zoom:{self._zoom_setting}")
        return self.get_status()

    def set_overlay_enabled(self, enabled: bool) -> dict:
        """Toggle the live tracking & status HUD overlay on the camera feed."""
        with self._lock:
            self._overlay_enabled = bool(enabled)
            self._save_vision_prefs_locked()
            self._log("info", f"Live Feed HUD {'ON' if enabled else 'OFF'}")
        return self.get_status()

    def set_ai_control(self, active: bool, task: str = "") -> dict:
        """Toggle the visible 'AI IN CONTROL' indicator banner during agent self-tests or operation."""
        clean_task = (task or "").replace("—", "-").replace("–", "-").strip()[:64]
        with self._lock:
            self._ai_control_active = bool(active)
            self._ai_control_task = clean_task if active else ""
            if active:
                self._log("info", f"AI IN CONTROL: {self._ai_control_task or 'Active'}")
            else:
                self._log("info", "AI control released -> manual")
        self._notify()
        return self.get_status()

    def shutdown(self) -> None:
        try:
            self.set_ai_control(False)
            self.set_hold_focus(False)
            self.set_mode("off")
            self.recorder.wait_pending_finalizers(timeout_s=25.0)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Quick Focus (Multi-Peak Fly-Through), Next Focus & Hold Focus
    # ------------------------------------------------------------------
    def _resolve_z_sweep_bounds(self) -> tuple[float, float, str]:
        """Return safe (z_lo, z_hi, objective_name) inside active Z soft/channel limits."""
        st = self.stage.get_status()
        ax_z = next(a for a in st["axes"] if a["name"] == "Z")
        if not ax_z["online"]:
            raise RuntimeError("Z Focus servo is offline.")
        cur_z = float(ax_z["position_deg"] or 0.0)
        cal = st["calibration"]
        obj_name = cal["active_objective"]
        obj_cfg = cal["objectives"][obj_name]

        # Prefer calibrated channel floor/ceiling if both set, otherwise global Z min/max, else ±360 deg window
        z_floor = obj_cfg.get("z_floor_deg")
        z_ceil = obj_cfg.get("z_ceiling_deg")
        if z_floor is not None and z_ceil is not None:
            lo, hi = min(float(z_floor), float(z_ceil)), max(float(z_floor), float(z_ceil))
        elif ax_z["min_deg"] is not None and ax_z["max_deg"] is not None:
            lo, hi = float(ax_z["min_deg"]), float(ax_z["max_deg"])
        else:
            span = 120.0 if obj_name in ("40x", "100x") else 400.0
            lo = ax_z["min_deg"] if ax_z["min_deg"] is not None else cur_z - span
            hi = ax_z["max_deg"] if ax_z["max_deg"] is not None else cur_z + span

        # Always obey global limits & coverslip ceiling
        if ax_z["min_deg"] is not None:
            lo = max(lo, float(ax_z["min_deg"]))
        if ax_z["max_deg"] is not None:
            hi = min(hi, float(ax_z["max_deg"]))
        if z_ceil is not None:
            if int(cal.get("z_up_sign", 1)) >= 0:
                hi = min(hi, float(z_ceil))
            else:
                lo = max(lo, float(z_ceil))
        cg_ceil = getattr(self.stage, "z_crash_ceiling_deg", None)
        if cg_ceil is not None:
            if int(cal.get("z_up_sign", 1)) >= 0:
                hi = min(hi, float(cg_ceil))
            else:
                lo = max(lo, float(cg_ceil))
        if hi <= lo + 2.0:
            raise RuntimeError(f"Z sweep bounds too narrow ({lo:.1f}°..{hi:.1f}°).")
        return lo, hi, obj_name

    def _sample_sharpness_now(self) -> float:
        _seq, _ts, bgr = self.camera.get_latest_bgr()
        if bgr is None:
            raise RuntimeError("No live camera frame available (start OpenCV camera first).")
        stage_obj = getattr(self, "stage", None)
        obj_name = stage_obj.get_calibration().get("active_objective", "10x") if stage_obj is not None else "10x"
        return compute_center_focus_score(bgr, objective=obj_name)

    def _active_subject_info(self) -> tuple[Optional[int], Optional[tuple[int, int, int, int]]]:
        """Return (track_id, bbox) of the active target — prioritizes user-drawn ROI box first!"""
        with self._lock:
            if self._user_roi is not None:
                b = self._user_roi["bbox"]
                return -1, (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
            if not self._tracks:
                return None, None
            if self._locked_id is not None:
                locked = next((t for t in self._tracks if t.track_id == self._locked_id), None)
                if locked is not None:
                    return locked.track_id, locked.bbox
            best = next((t for t in self._tracks if t.hits >= 2), None)
            return (best.track_id, best.bbox) if best is not None else (None, None)

    def _active_subject_bbox(self) -> Optional[tuple[int, int, int, int]]:
        """Return active target bounding box (user ROI, locked track, or best live track)."""
        return self._active_subject_info()[1]

    def _update_user_roi_from_frame(self, bgr: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        """Track the user's drawn ROI box gently via strict local normalized template matching.

        Only shifts the box when the template has genuine visual contrast (std >= 8) and a
        high-confidence local peak (>= 0.68), preventing drift onto background haze or nearby specks.
        """
        with self._lock:
            roi = self._user_roi
            if roi is None:
                return None
            bx, by, bw, bh = [int(v) for v in roi["bbox"]]
            tmpl = roi.get("template")

        fh, fw = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if tmpl is not None and tmpl.shape[0] >= 10 and tmpl.shape[1] >= 10 and float(np.std(tmpl)) >= 8.0:
            pad = max(16, int(round(22 * (fw / 1280.0))))
            sx0 = max(0, bx - pad)
            sy0 = max(0, by - pad)
            sx1 = min(fw, bx + bw + pad)
            sy1 = min(fh, by + bh + pad)
            search = gray[sy0:sy1, sx0:sx1]
            if search.shape[0] > tmpl.shape[0] + 2 and search.shape[1] > tmpl.shape[1] + 2:
                res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
                _minv, maxv, _minl, maxl = cv2.minMaxLoc(res)
                if maxv >= 0.68:
                    nx = sx0 + int(maxl[0])
                    ny = sy0 + int(maxl[1])
                    # Smoothly follow moving object without snapping to distant identical specks
                    bx = int(round(0.55 * bx + 0.45 * nx))
                    by = int(round(0.55 * by + 0.45 * ny))
                    bx = max(0, min(fw - bw, bx))
                    by = max(0, min(fh - bh, by))
                    new_patch = gray[by : by + bh, bx : bx + bw]
                    if new_patch.shape == tmpl.shape:
                        tmpl = cv2.addWeighted(tmpl, 0.88, new_patch, 0.12, 0)

        sc = self._score_frame_or_subject(bgr, (bx, by, bw, bh))
        with self._lock:
            if self._user_roi is not None:
                self._user_roi["bbox"] = [bx, by, bw, bh]
                self._user_roi["template"] = tmpl
                self._user_roi["sharpness"] = round(float(sc), 1)
        return (bx, by, bw, bh)

    def set_user_roi(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str = "",
        auto_focus: bool = True,
        norm_x: Optional[float] = None,
        norm_y: Optional[float] = None,
        norm_w: Optional[float] = None,
        norm_h: Optional[float] = None,
    ) -> dict:
        """Pin a user-drawn ROI box on the live feed (mapped accurately across 1080p/720p and Digital Zoom).

        Also snapshots the exact release-moment BGR frame so fast swimmers can still be labeled
        cleanly even if they swim away before the user finishes typing a label.
        """
        _seq, _ts, bgr = self.camera.get_latest_bgr()
        if bgr is None:
            raise RuntimeError("No live camera frame available.")
        fh, fw = bgr.shape[:2]
        if (
            norm_x is not None
            and norm_y is not None
            and norm_w is not None
            and norm_h is not None
        ):
            with self._lock:
                vx0, vy0, vw, vh = self._last_view_rect
            if vw <= 0 or vh <= 0 or (vx0 + vw) > fw or (vy0 + vh) > fh:
                vx0, vy0, vw, vh = 0, 0, fw, fh
            x = int(round(vx0 + float(norm_x) * vw))
            y = int(round(vy0 + float(norm_y) * vh))
            w = int(round(float(norm_w) * vw))
            h = int(round(float(norm_h) * vh))
        x = max(0, min(fw - 16, int(x)))
        y = max(0, min(fh - 16, int(y)))
        w = max(16, min(fw - x, int(w)))
        h = max(16, min(fh - y, int(h)))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tmpl = gray[y : y + h, x : x + w].copy()
        init_sc = self._score_frame_or_subject(bgr, (x, y, w, h))
        clean_label = (label or "").strip()[:48]

        with self._lock:
            self._user_roi = {
                "bbox": [x, y, w, h],
                "label": clean_label,
                "template": tmpl,
                "sharpness": round(float(init_sc), 1),
                "capture_bgr": bgr.copy(),
                "capture_bbox": [x, y, w, h],
                "capture_sharpness": round(float(init_sc), 1),
            }
        self._log("ok", f"User ROI pinned ({w}x{h} at {x},{y})" + (f" [{clean_label}]" if clean_label else ""))

        if self._mode == "off":
            self.set_mode("observe", auto_record=False)

        focus_res = None
        if auto_focus and self.stage.get_status().get("connected"):
            focus_res = self.quick_focus_on_roi()

        return {
            "roi": self._public_user_roi(),
            "focus_result": focus_res,
            "vision": self.get_status(),
        }

    def _measure_settled_sharpness(
        self,
        target_z: float,
        bbox: Optional[tuple[int, int, int, int]],
        vel: int = 24,
        last_seq: int = -1,
    ) -> tuple[float, float, int]:
        """Move Z smoothly to target_z, flush UVC buffer settle frames, and average 2 crisp frames."""
        safe_z_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))
        actual_z = self.stage.move_axis_and_wait(
            "Z",
            target_z,
            profile_velocity=vel,
            profile_acceleration=10,
            goal_pwm=safe_z_pwm,
            timeout_s=3.5,
            tol_deg=0.65,
        )
        # Flush 2 camera frames so deceleration blur from the UVC ring buffer never leaks into the score
        for _ in range(2):
            sq, _ts, _frm = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.10)
            if sq >= 0:
                last_seq = sq
        vals = []
        for _ in range(2):
            sq, _ts, frm = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.12)
            if sq >= 0:
                last_seq = sq
            if frm is not None:
                vals.append(self._score_frame_or_subject(frm, bbox))
        return actual_z, (float(np.mean(vals)) if vals else 0.0), last_seq

    def _ramp_to_peak_z(
        self,
        start_z: float,
        start_s: float,
        direction: int,
        max_travel: float,
        lo: float,
        hi: float,
        bbox: Optional[tuple[int, int, int, int]],
        climb_vel: int = 24,
        stop_event: Optional[threading.Event] = None,
        last_seq: int = -1,
    ) -> tuple[float, float, int]:
        """Gentle, latency-compensated single-arc Z ramp in `direction` (+1/-1) with live encoder anchors.

        Starts softly (pacc=8), samples sharpness every frame at 30 fps, brakes immediately on peak
        roll-off (<82% of peak for 3 frames), respects Stop & Crash Guard, and aligns peak timestamp
        (-45ms camera latency) against live Z encoder anchors.
        """
        target_end = max(lo, min(hi, start_z + direction * max_travel))
        if abs(target_end - start_z) < 1.2:
            return start_z, start_s, last_seq

        start_stop_gen = getattr(self.stage, "stop_generation", 0)
        safe_z_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))
        t_ramp_start = time.monotonic()
        frame_samples: list[tuple[float, float]] = [(t_ramp_start, start_s)]
        z_anchors: list[tuple[float, float]] = [(t_ramp_start, start_z)]
        best_s = start_s
        best_t = t_ramp_start
        drop_frames = 0
        frame_i = 0

        with self.stage._lock:
            ax_z = self.stage._require_axis_online_locked("Z")
            orig_vel = max(1, ax_z.profile_velocity)
            orig_acc = max(1, ax_z.profile_acceleration)
            orig_pwm = self.stage._z_pwm_cap
            self.stage._write2_locked(ax_z.servo_id, 100, safe_z_pwm)
            self.stage._write4_locked(ax_z.servo_id, 108, 16)  # Smooth responsive ramp-up acceleration
            self.stage._write4_locked(ax_z.servo_id, 112, max(12, int(climb_vel)))
            self.stage._command_logical_ticks_locked(ax_z, ax_z.deg_to_logical_ticks(target_end), clamp_limits=True)

        est_s = abs(target_end - start_z) / max(8.0, climb_vel * 0.55)
        deadline = time.monotonic() + max(3.0, min(14.0, est_s + 3.0))
        try:
            while time.monotonic() < deadline:
                if (stop_event is not None and stop_event.is_set()) or getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    break
                sq, _ts, frm = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.08)
                now_f = time.monotonic()
                if sq >= 0 and sq != last_seq and frm is not None:
                    last_seq = sq
                    frame_i += 1
                    sc = self._score_frame_or_subject(frm, bbox)
                    frame_samples.append((now_f, sc))
                    with self._lock:
                        self._hold_focus_sharpness = sc
                    if sc > best_s:
                        best_s = sc
                        best_t = now_f
                        drop_frames = 0
                    elif sc < min(best_s * 0.78, best_s - 25.0):
                        drop_frames += 1
                        if drop_frames >= 3 and frame_i >= 7:
                            z_now, _m, _tr = self.stage.read_axis_live("Z")
                            z_anchors.append((time.monotonic(), z_now))
                            with self.stage._lock:
                                self.stage._halt_axis_locked(ax_z)
                            break
                if (frame_i % 3) == 0:
                    z_now, moving, tripped = self.stage.read_axis_live("Z")
                    z_anchors.append((time.monotonic(), z_now))
                    if tripped or getattr(self.stage, "stop_generation", 0) != start_stop_gen or (abs(z_now - target_end) <= 1.2 and not moving):
                        break
        finally:
            with self.stage._lock:
                if self.stage._connected and ax_z.online:
                    try:
                        self.stage._write4_locked(ax_z.servo_id, 112, orig_vel)
                        self.stage._write4_locked(ax_z.servo_id, 108, orig_acc)
                        self.stage._write2_locked(ax_z.servo_id, 100, orig_pwm)
                    except Exception:
                        pass

        if len(z_anchors) >= 2:
            at = np.array([a[0] for a in z_anchors], dtype=np.float64)
            az = np.array([a[1] for a in z_anchors], dtype=np.float64)
            best_z = float(np.interp(best_t - 0.045, at, az))
        else:
            best_z = z_anchors[-1][1] if z_anchors else start_z
        # Map -Z flank peak into unified +Z optical coordinates by adding measured Z gear backlash!
        if direction < 0 and self._z_backlash_deg > 0.0:
            best_z += self._z_backlash_deg
        return max(lo, min(hi, best_z)), best_s, last_seq

    def quick_focus_on_roi(self) -> dict:
        """Direction-first Focus ROI: never jumps fast away from a mostly-in-focus image!

          1. Perturb gently (±3.5° at 10x / ±1.2° at 40x) right from current Z to sense the true slope.
             - If one side improves: ramp smoothly in that winning direction until peak roll-off, then polish!
             - If it gets worse: immediately reverse and check the other direction!
             - If both sides get worse and center is already sharp: parabolic-fit right at the peak (~1.2s)!
          2. If ±3.5° sits on a flat blur plateau, try a gentle ±14° probe before escalating.
          3. Only if far out of focus on a completely flat plateau, sweep the green learned valid focus band.
        """
        with self._lock:
            if self._user_roi is None:
                raise RuntimeError("Draw a box on the camera feed first to set a reference ROI.")
            if self._focus_busy:
                raise RuntimeError("Autofocus sweep already in progress.")
            self._focus_busy = True
            was_hold = self._hold_focus_enabled
            pinned_bbox = tuple(int(v) for v in self._user_roi["bbox"])
        if was_hold:
            self.set_hold_focus(False)

        t0 = time.monotonic()
        try:
            lo, hi, obj_name = self._resolve_z_sweep_bounds()
            cur_z, _mov, _trip = self.stage.read_axis_live("Z")
            cal = self.stage.get_calibration()
            learned_band = cal["objectives"][obj_name].get("focus_band_deg")

            has_band = isinstance(learned_band, list) and len(learned_band) == 2 and learned_band[1] > learned_band[0] + 10.0
            b_lo = max(lo, float(learned_band[0])) if has_band else lo
            b_hi = min(hi, float(learned_band[1])) if has_band else hi

            prof = get_objective_vision_profile(obj_name)
            is_high_mag = obj_name in ("40x", "100x")
            tiny_step = float(prof["tiny_step_deg"])
            med_step = float(prof["med_step_deg"])
            ramp_vel = int(prof["ramp_vel"])
            max_ramp = float(prof["max_ramp_deg"])

            # Measure clean settled baseline right at cur_z without jumping away!
            _sq0, _ts0, bgr0 = self.camera.get_latest_bgr()
            first_dir = self._predict_z_direction(bgr0, bbox=pinned_bbox) if bgr0 is not None else 0
            if first_dir not in (-1, 1):
                first_dir = 1
            z0, s0, last_seq = self._measure_settled_sharpness(cur_z, pinned_bbox, vel=24)

            used_stage = "roi-hillclimb"
            best_z, best_s = z0, s0
            sample_count = 1
            locked_via_hill = False

            # Stage 1 & 2: Gentle local perturbation (±3.5° optical), escalating to medium (±14°) only if flat
            # Account for Z mechanical backlash when probing -Z from a +Z-loaded position so the lens actually moves!
            z_bl = self._z_backlash_deg if not is_high_mag else min(self._z_backlash_deg, 8.0)
            for p_name, step_deg in (("roi-perturb", tiny_step), ("roi-probe", med_step)):
                # Always probe +Z first (already loaded on +Z flank!), then -Z with backlash take-up
                step_pos = step_deg
                step_neg = step_deg + z_bl
                z_a = max(b_lo, min(b_hi, z0 + (step_pos if first_dir > 0 else -step_neg)))
                z_b = max(b_lo, min(b_hi, z0 + (-step_neg if first_dir > 0 else step_pos)))
                chosen_dir = 0
                probe_pts: list[tuple[float, float]] = [(z0, s0)]

                if abs(z_a - z0) >= 0.6:
                    za_act, sa, last_seq = self._measure_settled_sharpness(z_a, pinned_bbox, vel=24, last_seq=last_seq)
                    probe_pts.append((za_act, sa))
                    sample_count += 1
                    if sa > max(s0 * 1.07, s0 + 10.0):
                        chosen_dir = first_dir
                        best_z, best_s = za_act, sa

                # If first direction didn't clearly improve (or got worse!), immediately check the opposite direction!
                if chosen_dir == 0 and abs(z_b - z0) >= 0.6:
                    zb_act, sb, last_seq = self._measure_settled_sharpness(z_b, pinned_bbox, vel=26, last_seq=last_seq)
                    probe_pts.append((zb_act, sb))
                    sample_count += 1
                    if sb > max(s0 * 1.07, s0 + 10.0):
                        chosen_dir = -first_dir
                        best_z, best_s = zb_act, sb

                if chosen_dir != 0:
                    # Winning direction found! Ramp smoothly in that direction until peak roll-off, then polish!
                    used_stage = p_name
                    ramp_z, ramp_s, last_seq = self._ramp_to_peak_z(
                        best_z, best_s, chosen_dir, max_ramp, b_lo, b_hi, pinned_bbox, climb_vel=ramp_vel, last_seq=last_seq
                    )
                    best_z, best_s = self._fine_polish_z(ramp_z, obj_name, b_lo, b_hi, bbox=pinned_bbox)
                    sample_count += 12
                    locked_via_hill = True
                    break

                # If BOTH directions got noticeably worse than center (s0 clearly above both neighbors & >= 135),
                # we are ALREADY sitting right on the peak -> parabolic fit & snap to exact vertex!
                if len(probe_pts) == 3:
                    neighbors_max = max(probe_pts[1][1], probe_pts[2][1])
                    if s0 >= max(135.0, neighbors_max * 1.06):
                        used_stage = "roi-peak-fit"
                        best_z, best_s = self._fine_polish_z(z0, obj_name, b_lo, b_hi, bbox=pinned_bbox)
                        locked_via_hill = True
                        break

                # Return quietly to z0 before wider probe if needed
                if step_deg == tiny_step and abs(self.stage.read_axis_live("Z")[0] - z0) > 1.0:
                    self.stage.move_axis_and_wait("Z", z0, profile_velocity=28, profile_acceleration=12, goal_pwm=400, timeout_s=3.0)

            # Stage 3 fallback: ONLY if object was far out of focus on a completely flat plateau, sweep green band!
            if not locked_via_hill:
                used_stage = "roi-band" if has_band else "roi-wide"
                s_lo, s_hi = (b_lo, b_hi) if has_band else self._window_bounds(cur_z, 120.0 if is_high_mag else 360.0, lo, hi)
                sweep_vel = (20 if is_high_mag else 38)
                cur_now, _m, _tr = self.stage.read_axis_live("Z")
                samples = self._run_z_sweep_pass(
                    s_lo, s_hi, cur_now, lo, hi, obj_name, sweep_vel,
                    use_user_roi=True, fixed_roi_bbox=pinned_bbox, early_stop_peak=True,
                )
                if not samples:
                    raise RuntimeError("No focus samples captured during ROI sweep.")
                sample_count += len(samples)
                best_raw_z, _ = max(samples, key=lambda p: p[1])
                best_z, best_s = self._fine_polish_z(best_raw_z, obj_name, b_lo, b_hi, bbox=pinned_bbox)

            elapsed = round(time.monotonic() - t0, 2)
            # Refresh sharp template & reference capture now that the object is crystal clear!
            _sq, _ts, bgr_sharp = self.camera.get_latest_bgr()
            if bgr_sharp is not None:
                bx, by, bw, bh = pinned_bbox
                gray_sharp = cv2.cvtColor(bgr_sharp, cv2.COLOR_BGR2GRAY)
                with self._lock:
                    if self._user_roi is not None:
                        self._user_roi["template"] = gray_sharp[by : by + bh, bx : bx + bw].copy()
                        self._user_roi["sharpness"] = round(float(best_s), 1)
                        self._user_roi["capture_bgr"] = bgr_sharp.copy()
                        self._user_roi["capture_bbox"] = [bx, by, bw, bh]
                        self._user_roi["capture_sharpness"] = round(float(best_s), 1)
            if best_s >= 180.0:
                self.stage.record_focus_sample(best_z, reset=False)
            with self._lock:
                self._last_focus_time_s = elapsed
                self._hold_focus_sharpness = best_s
                self._focus_peaks = [{"z_deg": round(best_z, 2), "sharpness": round(best_s, 1)}]
                self._focus_peak_idx = 0
            self._log("ok", f"ROI Focus [{used_stage}] ({elapsed:.1f}s): locked User ROI at Z={best_z:+.1f}° (Sharp {best_s:.0f})")
            return {
                "stage": used_stage,
                "elapsed_s": elapsed,
                "samples": sample_count,
                "z_deg": round(best_z, 2),
                "sharpness": round(best_s, 1),
                "vision": self.get_status(),
            }
        finally:
            with self._lock:
                self._focus_busy = False
            if was_hold:
                self.set_hold_focus(True)

    def label_user_roi(self, label: str) -> dict:
        """Attach a user label to the pinned ROI and save cropped + full reference frames for AI/training.

        Uses the exact snapshot captured when the user drew the box (or refreshed by Focus ROI)
        so fast-moving creatures are preserved intact even if they swim out before Save is clicked!
        """
        import json
        from pathlib import Path

        clean_label = (label or "").strip()[:48]
        if not clean_label:
            raise RuntimeError("Label cannot be empty.")
        with self._lock:
            if self._user_roi is None:
                raise RuntimeError("Draw a box on the camera feed first before labeling.")
            self._user_roi["label"] = clean_label
            cap_bgr = self._user_roi.get("capture_bgr")
            if cap_bgr is not None:
                bgr = cap_bgr.copy()
                bx, by, bw, bh = [int(v) for v in self._user_roi.get("capture_bbox", self._user_roi["bbox"])]
                sc = float(self._user_roi.get("capture_sharpness", self._user_roi.get("sharpness", 0.0)))
            else:
                bgr = None
                bx, by, bw, bh = [int(v) for v in self._user_roi["bbox"]]
                sc = float(self._user_roi.get("sharpness", 0.0))

        if bgr is None:
            _seq, _ts, bgr = self.camera.get_latest_bgr()
        saved_crop = None
        if bgr is not None:
            labels_dir = Path(__file__).resolve().parent.parent.parent / "data" / "user_labels"
            labels_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_slug = "".join(ch if ch.isalnum() else "_" for ch in clean_label.lower()).strip("_") or "obj"
            crop_path = labels_dir / f"{stamp}_{safe_slug}_crop.jpg"
            full_path = labels_dir / f"{stamp}_{safe_slug}_full.jpg"
            pad = 20
            fh, fw = bgr.shape[:2]
            crop = bgr[max(0, by - pad) : min(fh, by + bh + pad), max(0, bx - pad) : min(fw, bx + bw + pad)]
            cv2.imwrite(str(crop_path), crop)
            cv2.imwrite(str(full_path), bgr)
            saved_crop = str(crop_path)
            rec = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "label": clean_label,
                "bbox": [bx, by, bw, bh],
                "sharpness": round(sc, 1),
                "stage_deg": self.stage.get_positions_snapshot(),
                "objective": self.stage.get_calibration().get("active_objective"),
                "crop_path": str(crop_path),
                "full_path": str(full_path),
            }
            with (labels_dir / "labels.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        self._log("ok", f"Saved labeled specimen '{clean_label}' ({bw}x{bh}px)")
        return {"roi": self._public_user_roi(), "saved_crop": saved_crop, "vision": self.get_status()}

    def clear_user_roi(self) -> dict:
        with self._lock:
            self._user_roi = None
        self._log("info", "Cleared user ROI box")
        return self.get_status()

    def _public_user_roi(self) -> Optional[dict]:
        with self._lock:
            if self._user_roi is None:
                return None
            return {
                "bbox": list(self._user_roi["bbox"]),
                "label": self._user_roi.get("label", ""),
                "sharpness": self._user_roi.get("sharpness", 0.0),
            }

    def _score_frame_or_subject(self, bgr: np.ndarray, bbox: Optional[tuple[int, int, int, int]]) -> float:
        """Score sharpness on a specific ROI using Gaussian(5x5)-denoised top-2% gradient energy
        while STILL rejecting uniform frosted back-pane texture (darkfield-safe!), or fall back to full-frame specimen score.
        When `_dive_track_id` is active, dynamically tracks that organism's live moving bounding box!"""
        stage_obj = getattr(self, "stage", None)
        obj_name = stage_obj.get_calibration().get("active_objective", "10x") if stage_obj is not None else "10x"
        eff_bbox = bbox
        lock = getattr(self, "_lock", None)
        if lock is not None and getattr(self, "_dive_track_id", None) is not None:
            with lock:
                dive_tid = self._dive_track_id
                if dive_tid is not None:
                    live_tr = next((t for t in self._tracks if t.track_id == dive_tid and t.misses <= 4), None)
                    if live_tr is not None:
                        eff_bbox = tuple(int(v) for v in live_tr.bbox)
        if eff_bbox is not None:
            # Unified darkfield-safe frosted diffuser check (NEVER zeros out teeming biological planes!)
            fm = analyze_focus_frame(bgr, objective=obj_name)
            if fm["is_diffuser"]:
                return 0.0
            fh, fw = bgr.shape[:2]
            x, y, bw, bh = eff_bbox
            pad = 16
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(fw, x + bw + pad), min(fh, y + bh + pad)
            if (x1 - x0) >= 8 and (y1 - y0) >= 8:
                # 5x5 Gaussian pre-blur kills raw 1280x720 CMOS shot noise (~4x lower floor) while
                # preserving real optical edges; top-2% gradient energy works equally well for tiny
                # sparse specks AND dense organic debris clumps filling >50% of the ROI box!
                gray = cv2.GaussianBlur(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                g2 = (gx * gx + gy * gy).ravel()
                n = len(g2)
                s_g2 = np.sort(g2)
                # Subtract only the quietest-10% noise floor (capped at 25), NEVER rejecting high roi_med
                # because dense debris clumps filling >50% of the box legitimately have high median gradient!
                noise_floor = min(25.0, float(s_g2[max(0, int(n * 0.10))]))
                lo_i = max(0, int(n * 0.98))
                hi_i = min(n, max(lo_i + 4, int(n * 0.998)))
                part = s_g2[lo_i:hi_i]
                top_val = float(np.mean(part)) if part.size else float(np.mean(g2))
                return max(0.0, top_val - noise_floor)
        return compute_center_focus_score(bgr, objective=obj_name)

    def _sample_fresh_sharpness(
        self,
        prev_seq: int = -1,
        bbox: Optional[tuple[int, int, int, int]] = None,
    ) -> tuple[int, float, float]:
        seq, _ts, bgr = self.camera.wait_for_bgr_frame(prev_seq, timeout_s=0.18)
        if bgr is None:
            seq, _ts, bgr = self.camera.get_latest_bgr()
        if bgr is None:
            raise RuntimeError("No live camera frame available (start OpenCV camera first).")
        return seq, self._score_frame_or_subject(bgr, bbox), compute_signed_defocus_cue(bgr, bbox=bbox)

    def _predict_z_direction(self, bgr: np.ndarray, bbox: Optional[tuple[int, int, int, int]] = None) -> int:
        """Predict signed Z direction (+1 or -1) to improve focus, or 0 if already neutral/uncalibrated."""
        with self._lock:
            slope = self._defocus_cue_slope
            zero = self._defocus_cue_zero
        if slope == 0:
            return 0
        cue = compute_signed_defocus_cue(bgr, bbox=bbox)
        delta = cue - zero
        if abs(delta) < 0.012:
            return 0
        # If delta * slope > 0 we're on the +Z side of peak -> move -1 (-Z) back toward peak!
        return -1 if (delta * slope) > 0 else 1

    def _fine_polish_z(
        self,
        center_z: float,
        obj_name: str,
        lo: float,
        hi: float,
        bbox: Optional[tuple[int, int, int, int]] = None,
    ) -> tuple[float, float]:
        """Unidirectional (+Z) anti-backlash 3-point micro-polish + parabolic vertex fit."""
        prof = get_objective_vision_profile(obj_name)
        step = float(prof["polish_step_deg"])
        pre_drop = (self._z_backlash_deg + 3.0) if self._z_backlash_deg > 0.0 else 0.0
        pts = [max(lo, min(hi, center_z + k * step)) for k in (-1, 0, 1)]
        measured: list[tuple[float, float, float]] = []  # (z, sharpness, signed_cue)
        last_seq = -1
        start_stop_gen = getattr(self.stage, "stop_generation", 0)
        safe_z_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))

        # Pre-approach from below pts[0] so all 3 polish samples are loaded identically on the +Z flank!
        # Also rapidly transit if far away (>18 deg) so long hops never time out at slow polish speed.
        cur_now, _m, _tr = self.stage.read_axis_live("Z")
        preload_z = max(lo, pts[0] - pre_drop)
        if abs(cur_now - preload_z) > 18.0 or (pre_drop > 0.0 and cur_now > (pts[0] - pre_drop + 1.0)):
            hop_deg = abs(preload_z - cur_now)
            hop_vel = 52 if hop_deg > 25.0 else 42
            hop_to = max(5.0, hop_deg / 22.0 + 3.5)
            self.stage.move_axis_and_wait(
                "Z", preload_z, profile_velocity=hop_vel, profile_acceleration=18, goal_pwm=safe_z_pwm, timeout_s=hop_to, tol_deg=1.2
            )
            if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                raise RuntimeError("Focus polish cancelled by Stop.")

        for pz in pts:
            if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                raise RuntimeError("Focus polish cancelled by Stop.")
            actual_z = self.stage.move_axis_and_wait(
                "Z",
                pz,
                profile_velocity=28,
                profile_acceleration=11,
                goal_pwm=safe_z_pwm,
                timeout_s=5.0,
                tol_deg=0.65,
            )
            last_seq, _s0, _c0 = self._sample_fresh_sharpness(last_seq, bbox=bbox)
            last_seq, _s1, _c1 = self._sample_fresh_sharpness(last_seq, bbox=bbox)
            last_seq, s, cue = self._sample_fresh_sharpness(last_seq, bbox=bbox)
            measured.append((actual_z, s, cue))

        # If the highest point sits at an edge (still climbing!), walk extra steps in the
        # improving direction so we ALWAYS bracket the true razor-sharp vertex instead of stopping on a flank!
        max_walk = 6 if obj_name in ("40x", "100x") else 4
        for _ in range(max_walk):
            if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                raise RuntimeError("Focus polish cancelled by Stop.")
            best_i = max(range(len(measured)), key=lambda i: measured[i][1])
            if best_i == len(measured) - 1:
                next_z = min(hi, measured[-1][0] + step)
                if next_z <= measured[-1][0] + 0.5:
                    break
                actual_z = self.stage.move_axis_and_wait(
                    "Z", next_z, profile_velocity=28, profile_acceleration=11, goal_pwm=safe_z_pwm, timeout_s=5.0, tol_deg=0.65
                )
                last_seq, _s0, _c0 = self._sample_fresh_sharpness(last_seq, bbox=bbox)
                last_seq, _s1, _c1 = self._sample_fresh_sharpness(last_seq, bbox=bbox)
                last_seq, s, cue = self._sample_fresh_sharpness(last_seq, bbox=bbox)
                measured.append((actual_z, s, cue))
                if s <= measured[-2][1] * 1.02:
                    break
            elif best_i == 0:
                next_z = max(lo, measured[0][0] - step)
                if next_z >= measured[0][0] - 0.5:
                    break
                if pre_drop > 0.0:
                    self.stage.move_axis_and_wait(
                        "Z", max(lo, next_z - pre_drop), profile_velocity=42, profile_acceleration=14, goal_pwm=safe_z_pwm, timeout_s=4.0, tol_deg=1.0
                    )
                actual_z = self.stage.move_axis_and_wait(
                    "Z", next_z, profile_velocity=28, profile_acceleration=11, goal_pwm=safe_z_pwm, timeout_s=5.0, tol_deg=0.65
                )
                last_seq, _s0, _c0 = self._sample_fresh_sharpness(last_seq, bbox=bbox)
                last_seq, _s1, _c1 = self._sample_fresh_sharpness(last_seq, bbox=bbox)
                last_seq, s, cue = self._sample_fresh_sharpness(last_seq, bbox=bbox)
                measured.insert(0, (actual_z, s, cue))
                if s <= measured[1][1] * 1.02:
                    break
            else:
                break

        # Auto-calibrate signed chromatic defocus slope across the 3 points bracketing the peak
        best_i = max(range(len(measured)), key=lambda i: measured[i][1])
        best_z, best_s, _best_c = measured[best_i]

        if 0 < best_i < len(measured) - 1:
            z_m, s_m, c_m = measured[best_i - 1]
            z_0, s_0, _c0 = measured[best_i]
            z_p, s_p, c_p = measured[best_i + 1]
            if (z_p - z_m) >= 1.5 and abs(c_p - c_m) >= 0.015:
                with self._lock:
                    self._defocus_cue_slope = 1 if (c_p - c_m) > 0 else -1
            denom = s_m - 2.0 * s_0 + s_p
            if denom < -1e-6:
                offset_frac = max(-0.5, min(0.5, 0.5 * (s_m - s_p) / denom))
                best_z = max(lo, min(hi, z_0 + offset_frac * (0.5 * (z_p - z_m))))

        if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
            raise RuntimeError("Focus polish cancelled by Stop.")

        # Unidirectional +Z final landing: if best_z is below current Z (pts[-1]), pre-drop past backlash then glide +Z!
        if pre_drop > 0.0 and best_z < (measured[-1][0] - 0.5):
            preload_final = max(lo, best_z - pre_drop)
            self.stage.move_axis_and_wait(
                "Z", preload_final, profile_velocity=42, profile_acceleration=14, goal_pwm=safe_z_pwm, timeout_s=4.0, tol_deg=1.0
            )
            if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                raise RuntimeError("Focus polish cancelled by Stop.")
        final_z = self.stage.move_axis_and_wait(
            "Z",
            best_z,
            profile_velocity=24,
            profile_acceleration=10,
            goal_pwm=safe_z_pwm,
            timeout_s=4.0,
            tol_deg=0.6,
        )
        last_seq, _s0, _c0 = self._sample_fresh_sharpness(last_seq, bbox=bbox)
        last_seq, _s1, _c1 = self._sample_fresh_sharpness(last_seq, bbox=bbox)
        _seq, final_s, final_cue = self._sample_fresh_sharpness(last_seq, bbox=bbox)
        with self._lock:
            self._defocus_cue_zero = final_cue
            self._signed_z_pred = "0" if self._defocus_cue_slope != 0 else "?"
        return final_z, final_s

    def _window_bounds(self, center_z: float, span: float, lo: float, hi: float) -> tuple[float, float]:
        """Compute [sweep_lo, sweep_hi] of width `span` around `center_z`, clamped cleanly to [lo, hi]."""
        if (hi - lo) <= span * 1.1:
            return lo, hi
        half = span * 0.5
        s_lo = max(lo, center_z - half)
        s_hi = min(hi, center_z + half)
        if (s_hi - s_lo) < span:
            if s_lo <= lo + 1.0:
                s_hi = min(hi, s_lo + span)
            elif s_hi >= hi - 1.0:
                s_lo = max(lo, s_hi - span)
        return s_lo, s_hi

    def _watched_z_glide(
        self,
        start_z: float,
        end_z: float,
        lo: float,
        hi: float,
        obj_name: str,
        eff_vel: int,
        use_user_roi: bool = False,
        fixed_roi_bbox: Optional[tuple[int, int, int, int]] = None,
        early_stop_peak: bool = False,
        start_stop_gen: Optional[int] = None,
    ) -> tuple[list[tuple[float, float]], bool]:
        """Execute ONE camera-watched Z glide from current position toward `end_z` (ZERO blind motion!).

        Returns (samples, stopped_early_on_peak). Automatically compensates -Z gear backlash so
        peak coordinates always align with unidirectional +Z polish!
        """
        stop_gen = getattr(self.stage, "stop_generation", 0) if start_stop_gen is None else start_stop_gen
        safe_z_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))
        frame_scores: list[tuple[float, float]] = []
        z_anchors: list[tuple[float, float]] = []
        stopped_on_peak = False

        z0, _m0, tr0 = self.stage.read_axis_live("Z")
        if tr0 or getattr(self.stage, "stop_generation", 0) != stop_gen:
            return [], False
        if abs(end_z - z0) < 1.0:
            return [], False
        z_anchors.append((time.monotonic(), z0))
        sweeping_down = end_z < z0

        with self.stage._lock:
            ax_z = self.stage._require_axis_online_locked("Z")
            orig_vel = max(1, ax_z.profile_velocity)
            orig_acc = max(1, ax_z.profile_acceleration)
            orig_pwm = self.stage._z_pwm_cap
            self.stage._write2_locked(ax_z.servo_id, 100, safe_z_pwm)
            # Gentle low-torque acceleration on upward (+Z) 40x/100x glides lifting stage against gravity
            # cuts inertial peak torque on the Z coupler by ~3x to prevent multi-hour cumulative slip!
            up_hm = (not sweeping_down) and str(obj_name or "").strip().lower() in ("40x", "100x")
            glide_acc = 6 if up_hm else 16
            glide_vel = min(int(eff_vel), 22) if up_hm else int(eff_vel)
            self.stage._write4_locked(ax_z.servo_id, 108, glide_acc)
            self.stage._write4_locked(ax_z.servo_id, 112, max(12, glide_vel))
            target_ticks = ax_z.deg_to_logical_ticks(end_z)
            self.stage._command_logical_ticks_locked(ax_z, target_ticks, clamp_limits=True)

        last_seq = -1
        frame_i = 0
        run_peak = 0.0
        post_peak_drops = 0
        init_scores: list[float] = []
        noise_floor = 0.0
        est_s = abs(end_z - z0) / max(10.0, eff_vel * 0.55)
        deadline = time.monotonic() + max(6.0, min(30.0, est_s + 4.0))
        try:
            while time.monotonic() < deadline:
                if getattr(self.stage, "stop_generation", 0) != stop_gen:
                    break
                seq, _ts, bgr = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.08)
                now_f = time.monotonic()
                if bgr is not None and seq != last_seq:
                    last_seq = seq
                    frame_i += 1
                    if use_user_roi:
                        roi_box = fixed_roi_bbox if fixed_roi_bbox is not None else self._active_subject_bbox()
                        sc = self._score_frame_or_subject(bgr, roi_box)
                    else:
                        sc = compute_center_focus_score(bgr, objective=obj_name)
                    frame_scores.append((now_f, sc))
                    with self._lock:
                        self._hold_focus_sharpness = sc
                    if len(init_scores) < 5:
                        init_scores.append(sc)
                        noise_floor = float(np.median(init_scores))
                    if early_stop_peak and frame_i >= 5:
                        if sc > run_peak:
                            run_peak = sc
                            post_peak_drops = 0
                        else:
                            # Relative live peak threshold: catches crisp sparse/4x peaks (~40-90) AND strong 10x/40x peaks!
                            peak_min = max(32.0, noise_floor * 2.2, noise_floor + 24.0)
                            if run_peak >= peak_min and sc < run_peak * 0.65:
                                post_peak_drops += 1
                                if post_peak_drops >= 3:
                                    z_now, _m, _tr = self.stage.read_axis_live("Z")
                                    z_anchors.append((time.monotonic(), z_now))
                                    with self.stage._lock:
                                        self.stage._halt_axis_locked(ax_z)
                                    stopped_on_peak = True
                                    break
                if (frame_i % 3) == 0:
                    z_now, moving, tripped = self.stage.read_axis_live("Z")
                    z_anchors.append((time.monotonic(), z_now))
                    if tripped or getattr(self.stage, "stop_generation", 0) != stop_gen:
                        break
                    if abs(z_now - end_z) <= 2.2 and not moving:
                        break
        finally:
            with self.stage._lock:
                if self.stage._connected and ax_z.online:
                    try:
                        self.stage._write4_locked(ax_z.servo_id, 112, orig_vel)
                        self.stage._write4_locked(ax_z.servo_id, 108, orig_acc)
                        self.stage._write2_locked(ax_z.servo_id, 100, orig_pwm)
                    except Exception:
                        pass

        samples: list[tuple[float, float]] = []
        bl_shift = self._z_backlash_deg if (sweeping_down and self._z_backlash_deg > 0.0) else 0.0
        if frame_scores and len(z_anchors) >= 2:
            at = np.array([a[0] for a in z_anchors], dtype=np.float64)
            az = np.array([a[1] for a in z_anchors], dtype=np.float64)
            span_t = float(at[-1] - at[0])
            mean_frame_dt = span_t / max(1, len(frame_scores) - 1)
            lat_s = 0.035 if (span_t >= 0.15 and mean_frame_dt >= 0.015) else 0.0
            for tf, sc in frame_scores:
                z_est = float(np.interp(tf - lat_s, at, az)) + bl_shift
                samples.append((max(lo, min(hi, z_est)), sc))
        elif frame_scores:
            z_only = (z_anchors[0][1] if z_anchors else start_z) + bl_shift
            samples = [(max(lo, min(hi, z_only)), sc) for _tf, sc in frame_scores]
        return samples, stopped_on_peak

    def _run_z_sweep_pass(
        self,
        sweep_lo: float,
        sweep_hi: float,
        cur_z: float,
        lo: float,
        hi: float,
        obj_name: str,
        sweep_vel: int,
        use_user_roi: bool = False,
        fixed_roi_bbox: Optional[tuple[int, int, int, int]] = None,
        early_stop_peak: bool = False,
        start_at_cur: bool = False,
    ) -> list[tuple[float, float]]:
        """Execute a camera-watched, non-blurring 30 fps Z sweep across [sweep_lo, sweep_hi] (ZERO blind jumps!)."""
        start_stop_gen = getattr(self.stage, "stop_generation", 0)
        eff_vel = min(int(sweep_vel), 22) if obj_name in ("40x", "100x") else min(int(sweep_vel), 56)

        if start_at_cur:
            target_end = sweep_lo if abs(cur_z - sweep_lo) > abs(cur_z - sweep_hi) else sweep_hi
            samples, _hit = self._watched_z_glide(
                cur_z, target_end, lo, hi, obj_name, eff_vel,
                use_user_roi=use_user_roi, fixed_roi_bbox=fixed_roi_bbox,
                early_stop_peak=early_stop_peak, start_stop_gen=start_stop_gen,
            )
            return samples

        if abs(cur_z - sweep_lo) <= abs(cur_z - sweep_hi):
            start_z, end_z = sweep_lo, sweep_hi
        else:
            start_z, end_z = sweep_hi, sweep_lo

        # Even the positioning move to `start_z` is camera-watched — if we cross a crisp focal plane
        # on the way to `start_z`, BRAKE immediately instead of blindly flying past it!
        pre_samples: list[tuple[float, float]] = []
        if abs(cur_z - start_z) > 2.5:
            pre_vel = min(max(eff_vel, 24), 56) if obj_name not in ("40x", "100x") else min(eff_vel, 22)
            pre_samples, pre_hit = self._watched_z_glide(
                cur_z, start_z, lo, hi, obj_name, pre_vel,
                use_user_roi=use_user_roi, fixed_roi_bbox=fixed_roi_bbox,
                early_stop_peak=early_stop_peak, start_stop_gen=start_stop_gen,
            )
            if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                return []
            if pre_hit and pre_samples:
                return pre_samples

        cur_after, _m, tr_after = self.stage.read_axis_live("Z")
        if tr_after or getattr(self.stage, "stop_generation", 0) != start_stop_gen:
            return pre_samples
        main_samples, _hit = self._watched_z_glide(
            cur_after, end_z, lo, hi, obj_name, eff_vel,
            use_user_roi=use_user_roi, fixed_roi_bbox=fixed_roi_bbox,
            early_stop_peak=early_stop_peak, start_stop_gen=start_stop_gen,
        )
        return main_samples if main_samples else pre_samples

    def capture_cinema_tripod_clip(
        self,
        duration_s: float = 6.5,
        preroll_s: float = 1.2,
        look_mode: Optional[str] = None,
    ) -> dict:
        """Capture a direct motionless 1080p Studio Tripod HD clip through Cinema Auto-Director (v5.9).

        Ideal for manual 1-click wildlife filming or active colony targeting: captures native 1920x1080
        Full-360 Darkfield frames at 20 FPS, then runs `cinema_polish_tripod_clip` + `verify_clip_living_motion`
        synchronously so only genuinely living, sharp, pixel-locked HD clips enter `catalog.db`.
        """
        from app.vision.recorder import verify_clip_living_motion

        dur = float(np.clip(duration_s, 2.8, 16.0))
        pre = float(np.clip(preroll_s, 0.0, 2.5))
        if self.recorder.is_recording:
            return {"ok": False, "reason": "recorder already active"}
        seq0, _ts0, fr0 = self.camera.get_latest_bgr()
        if fr0 is None or fr0.size == 0:
            return {"ok": False, "reason": "camera frame unavailable"}
        h, w = fr0.shape[:2]
        obj_name = str(self.stage.get_calibration().get("active_objective", "10x"))
        clip_look = str(look_mode or (self._look_mode if self._contrast_enhance else "raw")).strip().lower()
        clip_still_fn = lambda img, _lk=clip_look: self._enhance_clip_still_bgr(img, fixed_look=_lk)

        preroll_bgr = (
            self.camera.get_preroll_frames(max_seconds=pre)
            if (pre > 0.05 and hasattr(self.camera, "get_preroll_frames"))
            else None
        )
        self._manual_direct_rec = True
        try:
            enc_id = self.recorder.start(
                frame_shape=(h, w),
                fps=20.0,
                objective=obj_name,
                track_id=0,
                preroll_frames=preroll_bgr,
                sharp_frame_thresh=1800.0,
                enhance_fn=clip_still_fn,
                enhance_still_fn=clip_still_fn,
                max_encode_fps=20.0,
                cinema_tripod_1080p=True,
            )
            self._log("ok", f"Direct Cinema Tripod capture {enc_id} ({dur:.1f}s @ 1080p {clip_look})")
            t_end = time.monotonic() + dur
            last_seq = -1
            pos_snap = self.stage.get_positions_snapshot()
            while time.monotonic() < t_end:
                seq, _ts, bgr = self.camera.get_latest_bgr()
                if bgr is not None and seq != last_seq:
                    last_seq = seq
                    self.recorder.write_frame(bgr, None, pos_snap)
                time.sleep(0.025)

            res = self.recorder.stop(
                discard_if_poor=False,
                min_duration_s=2.4,
                async_finalize=False,
                auto_stabilize=False,
            )
        finally:
            self._manual_direct_rec = False
        if not res or res.get("discarded"):
            reason = str((res or {}).get("reason") or "cinema_polish_rejected")
            self._log("info", f"Direct capture {enc_id} discarded: {reason}")
            return {"ok": False, "id": enc_id, "reason": reason}

        # Double-check final rendered 720p WebM living motion on stationary tripod!
        vp = self.catalog.encounters_dir / enc_id / "clip.webm"
        if vp.exists():
            living_ok, rig_ncc, rig_blob = verify_clip_living_motion(vp)
            if not living_ok:
                self.catalog.delete_encounter(enc_id)
                reason = f"static rigid scene (ncc={rig_ncc:.2f}, blob={rig_blob}px)"
                self._log("info", f"Direct capture {enc_id} discarded: {reason}")
                return {"ok": False, "id": enc_id, "reason": reason}

        self._log("ok", f"Direct Cinema Tripod saved {enc_id} ({res.get('duration_s', 0):.1f}s · S:100 · F:{res.get('peak_focus', 0):.0f})")
        return {"ok": True, **res}

    def _resolve_macro_reveal_bounds(
        self,
        st: dict,
    ) -> dict[str, tuple[Optional[float], Optional[float]]]:
        """Compute strict safe [lo, hi] degree limits for X, Y, and Z honoring axis soft limits,
        active objective XY funnel bounds, per-objective [z_min_deg, z_max_deg], coverslip z_ceiling_deg,
        crash guard ceiling, AND z_up_sign (+1 or -1)."""
        ax_map = {a["name"]: a for a in st.get("axes", [])}
        cal = st.get("calibration") or {}
        obj_name = str(cal.get("active_objective") or "10x")
        obj_cfg = (cal.get("objectives") or {}).get(obj_name) or {}
        xyb = obj_cfg.get("xy_bounds_deg") or {}
        z_up_sign = int(cal.get("z_up_sign", 1))

        bounds: dict[str, tuple[Optional[float], Optional[float]]] = {}
        for axis_name in ("X", "Y"):
            ax_d = ax_map.get(axis_name, {})
            k_min = "x_min" if axis_name == "X" else "y_min"
            k_max = "x_max" if axis_name == "X" else "y_max"
            lows = [
                float(v)
                for v in (ax_d.get("min_deg"), ax_d.get("effective_min_deg"), xyb.get(k_min))
                if v is not None
            ]
            highs = [
                float(v)
                for v in (ax_d.get("max_deg"), ax_d.get("effective_max_deg"), xyb.get(k_max))
                if v is not None
            ]
            lo = max(lows) if lows else None
            hi = min(highs) if highs else None
            if lo is not None and hi is not None and lo > hi:
                mid = 0.5 * (lo + hi)
                lo = hi = mid
            bounds[axis_name] = (lo, hi)

        ax_z = ax_map.get("Z", {})
        z_lows = [
            float(v)
            for v in (ax_z.get("min_deg"), ax_z.get("effective_min_deg"), obj_cfg.get("z_min_deg"))
            if v is not None
        ]
        z_highs = [
            float(v)
            for v in (ax_z.get("max_deg"), ax_z.get("effective_max_deg"), obj_cfg.get("z_max_deg"))
            if v is not None
        ]
        for ceil_val in (obj_cfg.get("z_ceiling_deg"), getattr(self.stage, "z_crash_ceiling_deg", None)):
            if ceil_val is not None:
                if z_up_sign >= 0:
                    z_highs.append(float(ceil_val))
                else:
                    z_lows.append(float(ceil_val))
        z_lo = max(z_lows) if z_lows else None
        z_hi = min(z_highs) if z_highs else None
        if z_lo is not None and z_hi is not None and z_lo > z_hi:
            # Always resolve any conflicting bounds strictly onto the coverslip-safe side!
            if z_up_sign >= 0:
                z_lo = z_hi
            else:
                z_hi = z_lo
        bounds["Z"] = (z_lo, z_hi)
        return bounds

    def record_macro_reveal(
        self,
        pan_dx_deg: float = 0.0,
        pan_dy_deg: float = 0.0,
        z_sweep_deg: float = 0.0,
        centered: bool = True,
        duration_s: float = 8.0,
        settle_s: float = 0.8,
        pan_vel: int = 8,
        look_mode: Optional[str] = None,
        label: Optional[str] = None,
        return_to_start: bool = True,
    ) -> dict:
        """Film a smooth, intentional cinema macro reveal pan (XY) and/or Z-focus optical sectioning glide.

        Encodes directly at native sensor resolution (1920x1080 @ 20 FPS VP80 WebM) using
        `capture_mode="macro_reveal"` so the tripod drift-rejection and static-scene discard gates never
        discard slow cinema reveals of giant desmids, algal filaments, colonial algae, or flexing rotifers.
        """
        st = self.stage.get_status()
        if not st.get("connected"):
            raise RuntimeError("Stage is not connected.")
        if not self.camera.get_status().get("streaming"):
            raise RuntimeError("Camera is not streaming.")
        if self._manual_direct_rec:
            raise RuntimeError("Another direct recording or macro reveal is already active.")

        dur = float(np.clip(float(duration_s), 3.0, 25.0))
        settle = float(np.clip(float(settle_s), 0.0, 5.0))
        vel_cap = int(np.clip(int(pan_vel), 4, 24))
        accel_glide = 8
        hold_s = 0.8

        cal = st.get("calibration") or {}
        obj_name = str(cal.get("active_objective") or "10x")
        ax_map = {a["name"]: a for a in st.get("axes", [])}
        bounds = self._resolve_macro_reveal_bounds(st)

        valid_looks = ("raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg")
        if look_mode is not None and str(look_mode).strip().lower() in valid_looks:
            clip_look = str(look_mode).strip().lower()
        else:
            active_look = (self._look_mode if self._contrast_enhance else "raw") or ("raw_wb" if obj_name == "40x" else "darkfield")
            clip_look = str(active_look).strip().lower()
            if clip_look not in valid_looks:
                clip_look = "raw_wb" if obj_name == "40x" else "darkfield"
        clip_still_fn = lambda img, _lk=clip_look: self._enhance_clip_still_bgr(img, fixed_look=_lk)

        def _clamp(val: float, lim: tuple[Optional[float], Optional[float]]) -> float:
            lo, hi = lim
            out = float(val)
            if lo is not None:
                out = max(float(lo), out)
            if hi is not None:
                out = min(float(hi), out)
            return out

        start_stop_gen = int(getattr(self.stage, "stop_generation", 0))

        def _is_cancelled() -> bool:
            return (int(getattr(self.stage, "stop_generation", 0)) != start_stop_gen) or self._stop_event.is_set()

        def _sleep_cancelable(wait_s: float) -> bool:
            end_m = time.monotonic() + max(0.0, float(wait_s))
            while time.monotonic() < end_m:
                if _is_cancelled():
                    return True
                time.sleep(min(0.04, max(0.005, end_m - time.monotonic())))
            return _is_cancelled()

        with self._lock:
            prev_hold = bool(self._hold_focus_enabled)
            prev_auto_record = bool(self._auto_record)
            prev_ai_active = bool(self._ai_control_active)
            prev_ai_task = str(self._ai_control_task or "")
            self._auto_record = False
            self._manual_direct_rec = True
            self._focus_busy = True

        cancelled = False
        enc_id: Optional[str] = None
        z_pwm = max(120, min(int(getattr(self.stage, "_z_pwm_cap", 420)), 260))

        try:
            if prev_hold:
                self.set_hold_focus(False)
            if self.recorder.is_recording:
                self.recorder.stop(discard_if_poor=True, async_finalize=False, auto_stabilize=False)
            self.set_ai_control(True, f"Macro Reveal ({obj_name})")

            if _is_cancelled():
                cancelled = True
                return {
                    "ok": False,
                    "cancelled": True,
                    "reason": "cancelled_by_stop",
                    "id": None,
                    "encounter_id": None,
                    "duration_s": 0.0,
                    "sharpness": 0.0,
                    "travel_deg": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                    "video_width": 0,
                    "video_height": 0,
                }

            # Read live starting positions for all online axes
            online_axes = {n: bool(ax_map.get(n, {}).get("online", False)) for n in ("X", "Y", "Z")}
            cur_pos: dict[str, float] = {}
            for name in ("X", "Y", "Z"):
                if online_axes[name]:
                    p_deg, _mv, _cg = self.stage.read_axis_live(name)
                    cur_pos[name] = float(p_deg)
                else:
                    cur_pos[name] = float(ax_map.get(name, {}).get("position_deg") or 0.0)

            req_deltas = {"X": float(pan_dx_deg), "Y": float(pan_dy_deg), "Z": float(z_sweep_deg)}
            start_pt: dict[str, float] = {}
            end_pt: dict[str, float] = {}
            ret_pt: dict[str, float] = {}
            for name in ("X", "Y", "Z"):
                c0 = cur_pos[name]
                d = req_deltas[name] if online_axes[name] else 0.0
                if centered:
                    p0_raw = c0 - 0.5 * d
                    p1_raw = c0 + 0.5 * d
                else:
                    p0_raw = c0
                    p1_raw = c0 + d
                start_pt[name] = _clamp(p0_raw, bounds[name])
                end_pt[name] = _clamp(p1_raw, bounds[name])
                ret_pt[name] = _clamp(c0, bounds[name])

            eff_d = {n: end_pt[n] - start_pt[n] for n in ("X", "Y", "Z")}
            active_axes = [
                n
                for n in ("X", "Y", "Z")
                if online_axes[n] and abs(eff_d[n]) >= (0.10 if n == "Z" else 0.05)
            ]

            # 1) Pre-position to (x0, y0, z0) with strictly clamped directional backlash preload FIRST
            bl_map = {
                "X": float(self._xy_backlash_deg.get("X", 1.18)),
                "Y": float(self._xy_backlash_deg.get("Y", 0.88)),
                "Z": float(self._z_backlash_deg or 5.0),
            }
            for name in active_axes:
                if _is_cancelled():
                    cancelled = True
                    break
                direction = 1.0 if eff_d[name] > 0.0 else -1.0
                pre_tgt = _clamp(start_pt[name] - direction * bl_map[name], bounds[name])
                cur_now, _mv, _cg = self.stage.read_axis_live(name)
                pre_vel = max(vel_cap, 16) if name in ("X", "Y") else max(vel_cap, 24)
                pre_pwm = z_pwm if name == "Z" else None
                if abs(pre_tgt - start_pt[name]) >= 0.05 and abs(pre_tgt - cur_now) >= 0.05:
                    self.stage.move_axis_and_wait(
                        name,
                        round(pre_tgt, 3),
                        profile_velocity=pre_vel,
                        profile_acceleration=14,
                        goal_pwm=pre_pwm,
                        timeout_s=10.0,
                        tol_deg=0.45 if name != "Z" else 1.2,
                    )
                if _is_cancelled():
                    cancelled = True
                    break
                cur_after_pre, _mv, _cg = self.stage.read_axis_live(name)
                if abs(start_pt[name] - cur_after_pre) >= 0.05:
                    self.stage.move_axis_and_wait(
                        name,
                        round(start_pt[name], 3),
                        profile_velocity=pre_vel,
                        profile_acceleration=12,
                        goal_pwm=pre_pwm,
                        timeout_s=10.0,
                        tol_deg=0.35 if name != "Z" else 0.8,
                    )
                if _is_cancelled():
                    cancelled = True
                    break

            if not cancelled and settle > 0.0:
                if _sleep_cancelable(settle):
                    cancelled = True

            if cancelled:
                return {
                    "ok": False,
                    "cancelled": True,
                    "reason": "cancelled_by_stop",
                    "id": None,
                    "encounter_id": None,
                    "duration_s": 0.0,
                    "sharpness": 0.0,
                    "travel_deg": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                    "video_width": 0,
                    "video_height": 0,
                }

            seq0, _ts0, fr0 = self.camera.get_latest_bgr()
            if fr0 is None or fr0.size == 0:
                raise RuntimeError("Camera frame unavailable for macro reveal.")
            h, w = fr0.shape[:2]

            reveal_tags: list[str] = []
            if "X" in active_axes or "Y" in active_axes:
                reveal_tags.append("slow_pan")
            if "Z" in active_axes:
                reveal_tags.append("z_glide")

            sharp_thr = float(get_objective_vision_profile(obj_name).get("sharp_track_min", 520.0))
            enc_id = self.recorder.start(
                frame_shape=(h, w),
                fps=20.0,
                objective=obj_name,
                track_id=0,
                sharp_frame_thresh=sharp_thr,
                enhance_fn=clip_still_fn,
                enhance_still_fn=clip_still_fn,
                max_encode_fps=20.0,
                cinema_tripod_1080p=False,
                capture_mode="macro_reveal",
                allow_intentional_pan=True,
                reveal_tags=reveal_tags,
            )
            self._log(
                "ok",
                f"Macro Reveal {enc_id} started ({obj_name}, {w}x{h} {clip_look}, "
                f"dXY=({eff_d['X']:+.2f}°, {eff_d['Y']:+.2f}°), dZ={eff_d['Z']:+.2f}°, {dur:.1f}s)",
            )

            # Record actual starting positions right as filming begins
            actual_start: dict[str, float] = {}
            for name in ("X", "Y", "Z"):
                if online_axes[name]:
                    p_deg, _mv, _cg = self.stage.read_axis_live(name)
                    actual_start[name] = float(p_deg)
                else:
                    actual_start[name] = cur_pos[name]

            t_rec_start = time.monotonic()
            last_seq = -1
            frame_step_s = 1.0 / 20.0
            next_frame_mono = t_rec_start

            def _capture_live_tick() -> None:
                nonlocal last_seq, next_frame_mono
                now_t = time.monotonic()
                if now_t < next_frame_mono:
                    time.sleep(min(0.025, next_frame_mono - now_t))
                    return
                seq, _ts, bgr = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.05)
                if bgr is None or bgr.size == 0:
                    seq, _ts, bgr = self.camera.get_latest_bgr()
                if bgr is not None and bgr.size > 0:
                    last_seq = seq
                    pos_snap = self.stage.get_positions_snapshot()
                    self.recorder.write_frame(bgr, None, pos_snap)
                next_frame_mono = max(time.monotonic(), next_frame_mono + frame_step_s)

            # 2) Establishing hold (0.8s for sharp XY pans; compact 0.20s for centered Z-glides so
            #    we don't linger motionless on the blurry outer bokeh skirt!)
            use_z_focal_dwell = bool(centered and ("Z" in active_axes) and abs(eff_d["Z"]) >= 2.0)
            eff_hold_s = 0.20 if use_z_focal_dwell else hold_s
            t_hold_end = t_rec_start + eff_hold_s
            while time.monotonic() < t_hold_end:
                if _is_cancelled():
                    cancelled = True
                    break
                _capture_live_tick()

            # 3) Synchronized cinema dolly glide across (x0->x1, y0->y1, z0->z1)
            glide_targets: dict[str, float] = {}
            glide_vels: dict[str, int] = {}
            if (not cancelled) and active_axes:
                glide_budget_s = max(1.0, dur - 2.0 * eff_hold_s)
                req_vels: dict[str, float] = {}
                gr_map: dict[str, float] = {}
                for name in active_axes:
                    gr = float(ax_map.get(name, {}).get("gear_ratio") or (1.5 if name == "Z" else 1.0))
                    gr_map[name] = max(0.05, gr)
                    deg_per_s_unit = 1.374 / gr_map[name]
                    req_vels[name] = abs(eff_d[name]) / max(0.25, glide_budget_s * deg_per_s_unit)

                max_req = max(req_vels.values()) if req_vels else 1.0
                if (max_req < 1.0) or use_z_focal_dwell:
                    # Timed 10 Hz cinema pacing:
                    # - For centered Z-glides: Focal-Center Dwell curve s(u) = 0.22*u + 0.78*(0.5 + 4*(u-0.5)^3)
                    #   glides briskly through blurry outer bokeh (~2.56x speed at u=0,1) and slows down
                    #   ~11.6x right through the razor-sharp focal core (70% of clip time inside central +-21% Z)!
                    # - For XY dollies / non-centered glides: classic ease-in/ease-out smoothstep 3u^2 - 2u^3.
                    wp_vels: dict[str, int] = {}
                    for name in active_axes:
                        if use_z_focal_dwell and name == "Z":
                            # Peak slope at u=0,1 is 2.56x average speed; allow enough vel to clear blur cleanly
                            wp_vels[name] = max(2, min(vel_cap, int(np.ceil(req_vels[name] * 2.8))))
                        elif req_vels[name] < 1.0:
                            wp_vels[name] = 1
                        else:
                            wp_vels[name] = max(1, min(vel_cap, int(np.ceil(req_vels[name] * 1.6))))
                    wp_accel = 4 if use_z_focal_dwell else 2
                    glide_targets = {name: round(end_pt[name], 3) for name in active_axes}
                    t_glide_start = time.monotonic()
                    wp_interval_s = 0.10
                    next_wp_mono = t_glide_start
                    last_wp_sent: dict[str, float] = {n: round(start_pt[n], 3) for n in active_axes}
                    crash_hit = False
                    while True:
                        if _is_cancelled():
                            cancelled = True
                            break
                        now_m = time.monotonic()
                        u = min(1.0, max(0.0, (now_m - t_glide_start) / max(0.25, glide_budget_s)))
                        if now_m >= next_wp_mono or u >= 1.0:
                            s_xy = (3.0 * u * u) - (2.0 * u * u * u)
                            s_z_dwell = (0.22 * u) + 0.78 * (0.5 + 4.0 * ((u - 0.5) ** 3))
                            wp_targets: dict[str, float] = {}
                            changed = False
                            for name in active_axes:
                                frac = s_z_dwell if (use_z_focal_dwell and name == "Z") else s_xy
                                tgt_val = round(
                                    _clamp(start_pt[name] + frac * eff_d[name], bounds[name]),
                                    3,
                                )
                                wp_targets[name] = tgt_val
                                if abs(tgt_val - last_wp_sent[name]) >= 0.015 or u >= 1.0:
                                    changed = True
                            if changed:
                                self.stage.start_synchronized_glide(
                                    wp_targets,
                                    wp_vels,
                                    accel=wp_accel,
                                    z_goal_pwm=z_pwm if "Z" in active_axes else None,
                                )
                                last_wp_sent = dict(wp_targets)
                            next_wp_mono = now_m + wp_interval_s
                        _capture_live_tick()
                        for name in active_axes:
                            _p_now, _is_mv, cg_trip = self.stage.read_axis_live(name)
                            if cg_trip:
                                crash_hit = True
                                break
                        if crash_hit:
                            self._log("warn", f"Macro Reveal {enc_id}: Crash Guard tripped during paced glide — halting cleanly")
                            break
                        if u >= 1.0:
                            break
                    # Brief final settle onto exact end_pt (<= 0.8s)
                    if (not cancelled) and (not crash_hit):
                        t_fin_end = time.monotonic() + 0.8
                        while time.monotonic() < t_fin_end:
                            if _is_cancelled():
                                cancelled = True
                                break
                            _capture_live_tick()
                            if all(
                                (not self.stage.read_axis_live(n)[1])
                                and abs(self.stage.read_axis_live(n)[0] - glide_targets[n]) <= (0.8 if n == "Z" else 0.35)
                                for n in active_axes
                            ):
                                break
                else:
                    for name in active_axes:
                        glide_targets[name] = round(end_pt[name], 3)
                        if max_req > float(vel_cap):
                            scaled = float(vel_cap) * (req_vels[name] / max_req)
                            glide_vels[name] = max(1, min(vel_cap, int(round(scaled))))
                        else:
                            glide_vels[name] = max(1, min(vel_cap, int(round(req_vels[name]))))

                    self.stage.start_synchronized_glide(
                        glide_targets,
                        glide_vels,
                        accel=accel_glide,
                        z_goal_pwm=z_pwm if "Z" in glide_targets else None,
                    )

                    est_glide_s = max(
                        abs(eff_d[n]) / max(0.4, glide_vels[n] * (1.374 / gr_map[n]))
                        for n in active_axes
                    )
                    glide_deadline = time.monotonic() + max(glide_budget_s + 3.0, est_glide_s + 4.0)
                    t_glide_start = time.monotonic()
                    settled_ticks = 0
                    while time.monotonic() < glide_deadline:
                        if _is_cancelled():
                            cancelled = True
                            break
                        _capture_live_tick()
                        all_arrived = True
                        crash_hit = False
                        for name in active_axes:
                            p_now, is_mv, cg_trip = self.stage.read_axis_live(name)
                            if cg_trip:
                                crash_hit = True
                                break
                            tol = 0.8 if name == "Z" else 0.35
                            if is_mv or abs(p_now - glide_targets[name]) > tol:
                                all_arrived = False
                        if crash_hit:
                            self._log("warn", f"Macro Reveal {enc_id}: Crash Guard tripped during glide — halting cleanly")
                            break
                        if all_arrived and (time.monotonic() - t_glide_start) >= 0.08:
                            settled_ticks += 1
                            if settled_ticks >= 2:
                                break
                        else:
                            settled_ticks = 0

                try:
                    self.stage.restore_axis_profiles(tuple(active_axes))
                except Exception:
                    pass

            # Record actual end positions right after glide completes
            actual_end: dict[str, float] = {}
            for name in ("X", "Y", "Z"):
                if online_axes[name]:
                    p_deg, _mv, _cg = self.stage.read_axis_live(name)
                    actual_end[name] = float(p_deg)
                else:
                    actual_end[name] = cur_pos[name]

            # 4) End frame hold (0.8s for XY pans, compact 0.20s for centered Z-glides)
            if not cancelled:
                t_end_hold = max(time.monotonic() + eff_hold_s, t_rec_start + dur)
                while time.monotonic() < t_end_hold:
                    if _is_cancelled():
                        cancelled = True
                        break
                    _capture_live_tick()

            if cancelled:
                if self.recorder.is_recording:
                    self.recorder.stop(discard_if_poor=True, async_finalize=False, auto_stabilize=False)
                if enc_id:
                    self.catalog.delete_encounter(enc_id)
                self._log("warn", f"Macro Reveal cancelled by stop_all ({enc_id})")
                return {
                    "ok": False,
                    "cancelled": True,
                    "reason": "cancelled_by_stop",
                    "id": None,
                    "encounter_id": None,
                    "duration_s": 0.0,
                    "sharpness": 0.0,
                    "travel_deg": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                    "video_width": 0,
                    "video_height": 0,
                }

            # 5) Stop & finalize cleanly (native 1080p WebM + sharpest best_frame.jpg + 16:9 best_crop.jpg)
            res = self.recorder.stop(
                discard_if_poor=False,
                async_finalize=False,
                auto_stabilize=False,
            )
            if not res or res.get("discarded"):
                reason = str((res or {}).get("reason") or "finalize_failed")
                return {"ok": False, "cancelled": False, "id": enc_id, "encounter_id": enc_id, "reason": reason}

            actual_dx = round(actual_end["X"] - actual_start["X"], 3)
            actual_dy = round(actual_end["Y"] - actual_start["Y"], 3)
            actual_dz = round(actual_end["Z"] - actual_start["Z"], 3)

            if label is not None and str(label).strip():
                final_label = str(label).strip()[:80]
            elif ("slow_pan" in reveal_tags) and ("z_glide" in reveal_tags):
                final_label = f"{obj_name} Macro Reveal Pan & Z-Glide"
            elif "z_glide" in reveal_tags:
                final_label = f"{obj_name} Macro Z-Glide"
            elif "slow_pan" in reveal_tags:
                final_label = f"{obj_name} Macro Reveal Pan"
            else:
                final_label = f"{obj_name} Macro Reveal"

            notes = (
                f"Macro Reveal ({obj_name}, {clip_look}): "
                f"dX={actual_dx:+.2f}°, dY={actual_dy:+.2f}°, dZ={actual_dz:+.2f}° "
                f"at vel<={vel_cap}, accel={accel_glide}."
            )
            annotated = self.catalog.annotate_encounter(
                enc_id=enc_id,
                taxon_label=final_label,
                agent_notes=notes,
            )
            saved_enc = annotated or self.catalog.get_encounter(enc_id) or res

            saved_w, saved_h = (w & ~1), (h & ~1)
            vp_str = saved_enc.get("video_path")
            if vp_str and Path(vp_str).exists():
                cap_v = cv2.VideoCapture(str(vp_str))
                if cap_v.isOpened():
                    vw = int(cap_v.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    vh = int(cap_v.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    if vw > 0 and vh > 0:
                        saved_w, saved_h = vw, vh
                    cap_v.release()

            # 6) Return cleanly to starting coordinates if requested and not cancelled
            if return_to_start and (not _is_cancelled()):
                for name in active_axes:
                    if _is_cancelled():
                        break
                    ret_vel = max(vel_cap, 16) if name in ("X", "Y") else max(vel_cap, 24)
                    ret_pwm = z_pwm if name == "Z" else None
                    self.stage.move_axis_and_wait(
                        name,
                        round(ret_pt[name], 3),
                        profile_velocity=ret_vel,
                        profile_acceleration=14,
                        goal_pwm=ret_pwm,
                        timeout_s=10.0,
                        tol_deg=0.45 if name != "Z" else 1.2,
                    )

            self._log(
                "ok",
                f"Macro Reveal saved {enc_id} ({saved_w}x{saved_h} · {saved_enc.get('duration_s', 0):.1f}s · "
                f"S:{saved_enc.get('smoothness_score', 0):.0f} · F:{saved_enc.get('peak_focus', 0):.0f})",
            )
            return {
                "ok": True,
                "cancelled": False,
                "id": enc_id,
                "encounter_id": enc_id,
                "objective": obj_name,
                "look_mode": clip_look,
                "label": final_label,
                "duration_s": round(float(saved_enc.get("duration_s", 0.0)), 2),
                "frame_count": int(saved_enc.get("frame_count", 0)),
                "peak_focus": round(float(saved_enc.get("peak_focus", 0.0)), 1),
                "sharpness": round(float(saved_enc.get("peak_focus", 0.0)), 1),
                "smoothness_score": round(float(saved_enc.get("smoothness_score", 100.0)), 1),
                "quality_score": round(float(saved_enc.get("quality_score", 0.0)), 1),
                "behavior_tags": list(saved_enc.get("behavior_tags") or []),
                "travel_deg": {"dx": actual_dx, "dy": actual_dy, "dz": actual_dz},
                "planned_span_deg": {
                    "dx": round(eff_d["X"], 3),
                    "dy": round(eff_d["Y"], 3),
                    "dz": round(eff_d["Z"], 3),
                },
                "endpoints_deg": {
                    "start": {"X": round(start_pt["X"], 3), "Y": round(start_pt["Y"], 3), "Z": round(start_pt["Z"], 3)},
                    "end": {"X": round(end_pt["X"], 3), "Y": round(end_pt["Y"], 3), "Z": round(end_pt["Z"], 3)},
                },
                "video_width": saved_w,
                "video_height": saved_h,
                "video_size": [saved_w, saved_h],
                "video_path": saved_enc.get("video_path"),
                "best_frame_path": saved_enc.get("best_frame_path"),
                "best_crop_path": saved_enc.get("best_crop_path"),
                "encounter": saved_enc,
            }
        finally:
            try:
                self.stage.restore_axis_profiles(("X", "Y", "Z"))
            except Exception:
                pass
            if self.recorder.is_recording:
                try:
                    self.recorder.stop(discard_if_poor=True, async_finalize=False, auto_stabilize=False)
                except Exception:
                    pass
                if cancelled and enc_id:
                    try:
                        self.catalog.delete_encounter(enc_id)
                    except Exception:
                        pass
            with self._lock:
                self._manual_direct_rec = False
                self._focus_busy = False
                self._auto_record = prev_auto_record
            try:
                self.set_ai_control(prev_ai_active, prev_ai_task)
            except Exception:
                pass
            if prev_hold:
                try:
                    self.set_hold_focus(True)
                except Exception:
                    pass
            self._notify()

    def spiral_acquire_macro_target(
        self,
        target_x_deg: Optional[float] = None,
        target_y_deg: Optional[float] = None,
        target_z_deg: Optional[float] = None,
        rings: int = 2,
        step_x_deg: Optional[float] = None,
        step_y_deg: Optional[float] = None,
        z_search_half_span_deg: float = 24.0,
        min_dark_px: int = 8000,
        min_area_px: int = 16000,
        min_sharp_norm: float = 35.0,
        center_target: bool = True,
    ) -> dict:
        """Jump to a seed map pin (or current live XYZ), actively lock Z across local slide tilt,
        execute an expanding square spiral search until a macro organism enters the narrow high-mag
        FOV, and optionally dead-center it via closed-loop `pan_by_screen_delta` + fine Z-polish.

        Strictly clamps all X, Y, Z moves inside active soft limits & coverslip `z_ceiling_deg`
        (honoring both `z_up_sign=+1` and `-1`), caps Z torque at `goal_pwm <= _z_pwm_cap`,
        checks `stage.stop_generation` on every spiral & Z step, and restores `hold_focus` /
        `auto_record` / AI control cleanly in `finally:`.
        """
        st = self.stage.get_status()
        if not st.get("connected"):
            raise RuntimeError("Stage is not connected.")
        if not self.camera.get_status().get("streaming"):
            raise RuntimeError("Camera is not streaming.")

        rings_i = int(np.clip(int(rings), 1, 4))
        z_half = float(np.clip(float(z_search_half_span_deg), 0.0, 180.0))
        min_dark = max(0, int(min_dark_px))
        min_area = max(0, int(min_area_px))
        min_sharp = max(0.0, float(min_sharp_norm))

        cal = st.get("calibration") or {}
        obj_name = str(cal.get("active_objective") or "40x")
        obj_cfg = (cal.get("objectives") or {}).get(obj_name) or {}
        ax_map = {a["name"]: a for a in st.get("axes", [])}
        online_axes = {n: bool(ax_map.get(n, {}).get("online", False)) for n in ("X", "Y", "Z")}
        bounds = self._resolve_macro_reveal_bounds(st)

        def _clamp(val: float, axis_name: str) -> float:
            lo, hi = bounds[axis_name]
            out = float(val)
            if lo is not None:
                out = max(float(lo), out)
            if hi is not None:
                out = min(float(hi), out)
            return out

        start_stop_gen = int(getattr(self.stage, "stop_generation", 0))

        def _is_cancelled() -> bool:
            return (int(getattr(self.stage, "stop_generation", 0)) != start_stop_gen) or self._stop_event.is_set()

        def _sleep_cancelable(wait_s: float) -> bool:
            end_m = time.monotonic() + max(0.0, float(wait_s))
            while time.monotonic() < end_m:
                if _is_cancelled():
                    return True
                time.sleep(min(0.03, max(0.005, end_m - time.monotonic())))
            return _is_cancelled()

        z_cap = int(getattr(self.stage, "_z_pwm_cap", 420))
        z_pwm = min(z_cap, max(120, min(z_cap, 240)))
        xy_vel = 24 if obj_name in ("40x", "100x") else 36
        z_vel = 24 if obj_name in ("40x", "100x") else 34

        with self._lock:
            if self._focus_busy:
                raise RuntimeError("Another autofocus or acquisition routine is already in progress.")
            prev_hold = bool(self._hold_focus_enabled)
            prev_auto_record = bool(self._auto_record)
            prev_ai_active = bool(self._ai_control_active)
            prev_ai_task = str(self._ai_control_task or "")
            prev_calibrating = bool(self._calibrating)
            self._auto_record = False
            self._focus_busy = True
            self._calibrating = True

        t0 = time.monotonic()
        steps_checked = 0
        seed_pos = {"X": 0.0, "Y": 0.0, "Z": 0.0}
        last_metrics = score_macro_object_frame(None)

        def _read_xyz_live() -> dict[str, float]:
            out_pos: dict[str, float] = {}
            for name in ("X", "Y", "Z"):
                if online_axes[name]:
                    try:
                        p_deg, _mv, _cg = self.stage.read_axis_live(name)
                        out_pos[name] = float(p_deg)
                        continue
                    except Exception:
                        pass
                out_pos[name] = float(ax_map.get(name, {}).get("position_deg") or 0.0)
            return out_pos

        def _build_return(
            ok: bool,
            found: bool,
            cancelled: bool,
            metrics: dict,
            centered: bool,
            step_x: float = 0.0,
            step_y: float = 0.0,
            reason: Optional[str] = None,
        ) -> dict:
            cur_xyz = _read_xyz_live()
            payload: dict = {
                "ok": bool(ok),
                "found": bool(found),
                "cancelled": bool(cancelled),
                "steps_checked": int(steps_checked),
                "landed_pos": {
                    "X": round(cur_xyz["X"], 3),
                    "Y": round(cur_xyz["Y"], 3),
                    "Z": round(cur_xyz["Z"], 3),
                },
                "offset_from_seed_deg": {
                    "dx": round(cur_xyz["X"] - seed_pos["X"], 3),
                    "dy": round(cur_xyz["Y"] - seed_pos["Y"], 3),
                    "dz": round(cur_xyz["Z"] - seed_pos["Z"], 3),
                },
                "metrics": dict(metrics),
                "centered": bool(centered),
                "objective": obj_name,
                "seed_pos": {
                    "X": round(seed_pos["X"], 3),
                    "Y": round(seed_pos["Y"], 3),
                    "Z": round(seed_pos["Z"], 3),
                },
                "step_deg": {"x": round(step_x, 3), "y": round(step_y, 3)},
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            if reason is not None:
                payload["reason"] = reason
            return payload

        try:
            if prev_hold:
                self.set_hold_focus(False)
            self.set_ai_control(True, f"Spiral Acquire ({obj_name})")

            cur_xyz = _read_xyz_live()
            seed_pos = {
                "X": _clamp(float(target_x_deg) if target_x_deg is not None else cur_xyz["X"], "X"),
                "Y": _clamp(float(target_y_deg) if target_y_deg is not None else cur_xyz["Y"], "Y"),
                "Z": _clamp(float(target_z_deg) if target_z_deg is not None else cur_xyz["Z"], "Z"),
            }

            if _is_cancelled():
                return _build_return(False, False, True, last_metrics, False, reason="cancelled_by_stop")

            def _move_axis_safe(
                axis_name: str,
                target_deg: float,
                vel: int,
                acc: int = 16,
                tol_deg: Optional[float] = None,
            ) -> tuple[float, bool, bool]:
                """Return (actual_pos_deg, moved, aborted_or_cancelled)."""
                if not online_axes.get(axis_name, False):
                    return cur_xyz.get(axis_name, 0.0), False, False
                if _is_cancelled():
                    p_now, _mv, _cg = self.stage.read_axis_live(axis_name)
                    return float(p_now), False, True
                clamped = _clamp(target_deg, axis_name)
                p_cur, _mv0, cg0 = self.stage.read_axis_live(axis_name)
                if cg0:
                    return float(p_cur), False, True
                min_delta = 0.08 if axis_name == "Z" else 0.04
                if abs(clamped - p_cur) < min_delta:
                    return float(p_cur), False, _is_cancelled()
                tol = float(tol_deg) if tol_deg is not None else (0.85 if axis_name == "Z" else 0.30)
                self.stage.move_axis_and_wait(
                    axis_name,
                    round(clamped, 3),
                    profile_velocity=vel,
                    profile_acceleration=acc,
                    goal_pwm=(z_pwm if axis_name == "Z" else None),
                    timeout_s=8.0,
                    tol_deg=tol,
                )
                p_after, _mv1, cg1 = self.stage.read_axis_live(axis_name)
                if axis_name in ("X", "Y"):
                    with self._lock:
                        self._sync_xy_slide_observer({axis_name: float(p_after)}, time.monotonic())
                return float(p_after), True, (_is_cancelled() or bool(cg1))

            def _grab_fresh_frame(settle_s: float = 0.04) -> tuple[Optional[np.ndarray], bool]:
                if settle_s > 0.0 and _sleep_cancelable(settle_s):
                    return None, True
                if _is_cancelled():
                    return None, True
                seq0, _ts0, fr0 = self.camera.get_latest_bgr()
                _seq1, _ts1, fr1 = self.camera.wait_for_bgr_frame(seq0, timeout_s=0.35)
                frame = fr1 if (fr1 is not None and fr1.size > 0) else fr0
                if frame is None or frame.size == 0:
                    raise RuntimeError("Camera frame unavailable during spiral acquisition.")
                return frame, _is_cancelled()

            def _sync_frame_geometry(frame: np.ndarray) -> tuple[int, int]:
                fh_f, fw_f = int(frame.shape[0]), int(frame.shape[1])
                with self._lock:
                    if self._zoom_curr <= 1.02 or self._last_view_rect[2] <= 0 or self._last_view_rect[3] <= 0:
                        self._last_frame_w = fw_f
                        self._last_frame_h = fh_f
                        self._last_view_rect = (0, 0, fw_f, fh_f)
                return fw_f, fh_f

            def _z_lock_local(
                center_z: float,
                half_span_deg: float,
                n_coarse: int = 8,
                do_refine: bool = True,
                keep_seed_if_empty: bool = True,
                extend_edge_steps: int = 0,
            ) -> tuple[float, dict, bool, bool]:
                """Clamped, low-torque local Z sweep returning (landed_z, landed_metrics, locked, cancelled)."""
                if (not online_axes["Z"]) or half_span_deg < 0.5:
                    fr_cur, canc = _grab_fresh_frame(settle_s=0.02)
                    if canc or fr_cur is None:
                        return center_z, last_metrics, False, True
                    return center_z, score_macro_object_frame(fr_cur, min_dark, min_area, min_sharp), False, False

                lo = _clamp(center_z - half_span_deg, "Z")
                hi = _clamp(center_z + half_span_deg, "Z")
                if (hi - lo) < 0.8:
                    fr_cur, canc = _grab_fresh_frame(settle_s=0.02)
                    if canc or fr_cur is None:
                        return _clamp(center_z, "Z"), last_metrics, False, True
                    return _clamp(center_z, "Z"), score_macro_object_frame(fr_cur, min_dark, min_area, min_sharp), False, False

                coarse_zs = [float(z_val) for z_val in np.linspace(lo, hi, max(3, int(n_coarse) + 1))]
                samples: list[tuple[float, float, dict]] = []
                for zt in coarse_zs:
                    if _is_cancelled():
                        return center_z, last_metrics, False, True
                    az, moved_z, aborted_z = _move_axis_safe("Z", zt, vel=z_vel, acc=18, tol_deg=0.9)
                    if aborted_z:
                        return az, last_metrics, False, True
                    fr_z, canc = _grab_fresh_frame(settle_s=(0.03 if moved_z else 0.01))
                    if canc or fr_z is None:
                        return az, last_metrics, False, True
                    mz = score_macro_object_frame(fr_z, min_dark, min_area, min_sharp)
                    samples.append((az, float(mz["sharp_norm"]), mz))

                # Optional boundary extension if focus is still climbing right at the bracket edge
                if extend_edge_steps > 0 and len(samples) >= 3:
                    step_ext = max(1.5, (hi - lo) / max(1, len(coarse_zs) - 1))
                    for _ in range(extend_edge_steps):
                        if _is_cancelled():
                            return samples[-1][0], samples[-1][2], False, True
                        bi_now = max(range(len(samples)), key=lambda i: samples[i][1])
                        if bi_now == len(samples) - 1:
                            nxt_z = _clamp(samples[-1][0] + step_ext, "Z")
                            if abs(nxt_z - samples[-1][0]) < 0.4:
                                break
                            az, moved_z, aborted_z = _move_axis_safe("Z", nxt_z, vel=z_vel, acc=18, tol_deg=0.8)
                            if aborted_z:
                                return az, samples[bi_now][2], False, True
                            fr_z, canc = _grab_fresh_frame(settle_s=(0.03 if moved_z else 0.01))
                            if canc or fr_z is None:
                                return az, samples[bi_now][2], False, True
                            mz = score_macro_object_frame(fr_z, min_dark, min_area, min_sharp)
                            samples.append((az, float(mz["sharp_norm"]), mz))
                            if float(mz["sharp_norm"]) <= samples[-2][1]:
                                break
                        elif bi_now == 0:
                            nxt_z = _clamp(samples[0][0] - step_ext, "Z")
                            if abs(nxt_z - samples[0][0]) < 0.4:
                                break
                            az, moved_z, aborted_z = _move_axis_safe("Z", nxt_z, vel=z_vel, acc=18, tol_deg=0.8)
                            if aborted_z:
                                return az, samples[bi_now][2], False, True
                            fr_z, canc = _grab_fresh_frame(settle_s=(0.03 if moved_z else 0.01))
                            if canc or fr_z is None:
                                return az, samples[bi_now][2], False, True
                            mz = score_macro_object_frame(fr_z, min_dark, min_area, min_sharp)
                            samples.insert(0, (az, float(mz["sharp_norm"]), mz))
                            if float(mz["sharp_norm"]) <= samples[1][1]:
                                break
                        else:
                            break

                best_i = max(range(len(samples)), key=lambda i: samples[i][1])
                best_z, best_s, best_m = samples[best_i]

                if best_s < 10.0:
                    # Featureless empty water across entire Z window: stay/return cleanly to clamped center_z
                    if keep_seed_if_empty and not _is_cancelled():
                        az_ret, moved_ret, aborted_ret = _move_axis_safe("Z", _clamp(center_z, "Z"), vel=z_vel, acc=18, tol_deg=0.9)
                        if aborted_ret:
                            return az_ret, best_m, False, True
                        fr_ret, canc = _grab_fresh_frame(settle_s=(0.03 if moved_ret else 0.01))
                        if canc or fr_ret is None:
                            return az_ret, best_m, False, True
                        return az_ret, score_macro_object_frame(fr_ret, min_dark, min_area, min_sharp), False, False
                    return samples[-1][0], samples[-1][2], False, False

                def _parabolic_peak(pts: list[tuple[float, float, dict]], idx: int) -> float:
                    if 0 < idx < len(pts) - 1:
                        zl, yl, _ = pts[idx - 1]
                        zc, yc, _ = pts[idx]
                        zr, yr, _ = pts[idx + 1]
                        denom = yl - 2.0 * yc + yr
                        if denom < -1e-6:
                            frac = float(np.clip(0.5 * (yl - yr) / denom, -0.45, 0.45))
                            return _clamp(zc + frac * 0.5 * (zr - zl), "Z")
                    return _clamp(pts[idx][0], "Z")

                target_best_z = _parabolic_peak(samples, best_i)

                if do_refine:
                    coarse_step = (hi - lo) / max(1, len(coarse_zs) - 1)
                    f_lo = _clamp(best_z - coarse_step, "Z")
                    f_hi = _clamp(best_z + coarse_step, "Z")
                    if (f_hi - f_lo) >= 1.2:
                        f_step = max(0.8, min(2.0, coarse_step / 3.0))
                        n_fine = max(3, min(9, int(round((f_hi - f_lo) / f_step)) + 1))
                        fine_samples: list[tuple[float, float, dict]] = []
                        for zf in np.linspace(f_lo, f_hi, n_fine):
                            if _is_cancelled():
                                return best_z, best_m, False, True
                            az, moved_z, aborted_z = _move_axis_safe("Z", float(zf), vel=z_vel, acc=16, tol_deg=0.6)
                            if aborted_z:
                                return az, best_m, False, True
                            fr_z, canc = _grab_fresh_frame(settle_s=(0.025 if moved_z else 0.01))
                            if canc or fr_z is None:
                                return az, best_m, False, True
                            mz = score_macro_object_frame(fr_z, min_dark, min_area, min_sharp)
                            fine_samples.append((az, float(mz["sharp_norm"]), mz))
                        if fine_samples:
                            fi = max(range(len(fine_samples)), key=lambda i: fine_samples[i][1])
                            if fine_samples[fi][1] >= best_s * 0.95:
                                target_best_z = _parabolic_peak(fine_samples, fi)

                az_fin, moved_fin, aborted_fin = _move_axis_safe("Z", target_best_z, vel=z_vel, acc=16, tol_deg=0.6)
                if aborted_fin:
                    return az_fin, best_m, False, True
                fr_fin, canc = _grab_fresh_frame(settle_s=(0.03 if moved_fin else 0.01))
                if canc or fr_fin is None:
                    return az_fin, best_m, False, True
                m_fin = score_macro_object_frame(fr_fin, min_dark, min_area, min_sharp)
                with self._lock:
                    self._patrol_anchor_z = az_fin
                return az_fin, m_fin, True, False

            # Grab initial frame to determine exact sensor aspect ratio & FOV spiral step
            fr_init, canc_init = _grab_fresh_frame(settle_s=0.0)
            if canc_init or fr_init is None:
                return _build_return(False, False, True, last_metrics, False, reason="cancelled_by_stop")
            fw, fh = _sync_frame_geometry(fr_init)

            # Default spiral steps = ~70% of active objective FOV from canonical 1280px deg_per_px_matrix
            mat_base = np.array(
                obj_cfg.get("deg_per_px_matrix", [[0.003, 0.0], [0.0, 0.003]]),
                dtype=np.float64,
            )
            if mat_base.shape != (2, 2):
                mat_base = np.array([[0.003, 0.0], [0.0, 0.003]], dtype=np.float64)
            canon_w = 1280.0
            canon_h = 1280.0 * (float(fh) / float(max(1, fw)))
            fov_x_deg = math.hypot(float(mat_base[0, 0]) * canon_w, float(mat_base[0, 1]) * canon_h)
            fov_y_deg = math.hypot(float(mat_base[1, 0]) * canon_w, float(mat_base[1, 1]) * canon_h)
            fallback_steps = {
                "4x": (12.0, 8.0),
                "10x": (3.8, 2.4),
                "40x": (1.20, 1.00),
                "100x": (0.48, 0.36),
            }
            fb_x, fb_y = fallback_steps.get(obj_name, (1.20, 1.00))
            eff_step_x = (
                float(np.clip(float(step_x_deg), 0.05, 45.0))
                if step_x_deg is not None
                else (round(float(np.clip(0.70 * fov_x_deg, 0.15, 35.0)), 3) if fov_x_deg >= 0.15 else fb_x)
            )
            eff_step_y = (
                float(np.clip(float(step_y_deg), 0.05, 45.0))
                if step_y_deg is not None
                else (round(float(np.clip(0.70 * fov_y_deg, 0.15, 35.0)), 3) if fov_y_deg >= 0.15 else fb_y)
            )

            # 1) Move safely to clamped seed (X, Y, Z) map pin
            for ax_n, vel_n in (("X", xy_vel), ("Y", xy_vel), ("Z", z_vel)):
                _p, _mv, aborted = _move_axis_safe(ax_n, seed_pos[ax_n], vel=vel_n, acc=18)
                if aborted:
                    return _build_return(
                        False, False, True, last_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                    )

            cur_z = _read_xyz_live()["Z"]

            # 2) Initial active tilt-aware Z-lock at seed pin
            m_seed: Optional[dict] = None
            if z_half > 0.0 and online_axes["Z"]:
                cur_z, m_seed, _z_ok, canc_z = _z_lock_local(
                    cur_z,
                    half_span_deg=z_half,
                    n_coarse=8,
                    do_refine=True,
                    keep_seed_if_empty=True,
                )
                last_metrics = m_seed
                if canc_z:
                    return _build_return(
                        False, False, True, last_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                    )

            # 3) Build expanding continuous square spiral up to (2*rings+1)^2 positions
            total_pts = (2 * rings_i + 1) ** 2
            spiral_grid: list[tuple[int, int]] = [(0, 0)]
            gx, gy = 0, 0
            dirs = ((1, 0), (0, 1), (-1, 0), (0, -1))
            seg_len = 1
            dir_i = 0
            while len(spiral_grid) < total_pts:
                for _ in range(2):
                    ddx, ddy = dirs[dir_i % 4]
                    for _ in range(seg_len):
                        if len(spiral_grid) >= total_pts:
                            break
                        gx += ddx
                        gy += ddy
                        spiral_grid.append((gx, gy))
                    dir_i += 1
                seg_len += 1

            waypoints: list[tuple[float, float]] = []
            for ix, iy in spiral_grid:
                wx = _clamp(seed_pos["X"] + float(ix) * eff_step_x, "X")
                wy = _clamp(seed_pos["Y"] + float(iy) * eff_step_y, "Y")
                if waypoints and any(abs(wx - px) < 0.05 and abs(wy - py) < 0.05 for px, py in waypoints):
                    continue
                waypoints.append((wx, wy))

            self._log(
                "info",
                f"Spiral Acquire [{obj_name}] starting from ({seed_pos['X']:+.2f}°, {seed_pos['Y']:+.2f}°, "
                f"{cur_z:+.1f}°): {len(waypoints)} stops, step=({eff_step_x:.2f}°, {eff_step_y:.2f}°)",
            )

            # 4) Execute expanding square spiral search with periodic micro-trim & defocused silhouette Z-lock
            found = False
            best_metrics = dict(last_metrics)
            best_score_rank = -1.0
            micro_half = min(10.0, max(4.0, 0.35 * z_half)) if z_half > 0.0 else 0.0

            for step_idx, (wx, wy) in enumerate(waypoints):
                if _is_cancelled():
                    return _build_return(
                        False, False, True, last_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                    )

                moved_xy = False
                if step_idx > 0:
                    _px, mv_x, ab_x = _move_axis_safe("X", wx, vel=xy_vel, acc=18, tol_deg=0.30)
                    if ab_x:
                        return _build_return(
                            False, False, True, last_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                        )
                    _py, mv_y, ab_y = _move_axis_safe("Y", wy, vel=xy_vel, acc=18, tol_deg=0.30)
                    if ab_y:
                        return _build_return(
                            False, False, True, last_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                        )
                    moved_xy = mv_x or mv_y

                steps_checked += 1

                if step_idx == 0 and m_seed is not None:
                    m = m_seed
                elif step_idx > 0 and (step_idx % 4 == 0) and micro_half >= 1.0 and online_axes["Z"]:
                    # Compact Z micro-trim every 4th spiral stop to track local slide tilt
                    cur_z, m, _zl_m, canc_m = _z_lock_local(
                        cur_z,
                        half_span_deg=micro_half,
                        n_coarse=4,
                        do_refine=False,
                        keep_seed_if_empty=True,
                    )
                    if canc_m:
                        return _build_return(
                            False, False, True, last_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                        )
                else:
                    fr, canc_f = _grab_fresh_frame(settle_s=(0.04 if moved_xy else 0.02))
                    if canc_f or fr is None:
                        return _build_return(
                            False, False, True, last_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                        )
                    m = score_macro_object_frame(fr, min_dark, min_area, min_sharp)

                last_metrics = m

                # If a giant defocused macro silhouette enters FOV before Z-lock caught up to tilt, lock Z right here!
                silhouette_seen = (
                    int(m["full_dark_px"]) >= int(0.55 * min_dark)
                    and int(m["full_area_px"]) >= int(0.55 * min_area)
                )
                if (not m["has_macro_target"]) and silhouette_seen and z_half > 0.0 and online_axes["Z"]:
                    cur_z, m, _zl_s, canc_s = _z_lock_local(
                        cur_z,
                        half_span_deg=z_half,
                        n_coarse=8,
                        do_refine=True,
                        keep_seed_if_empty=False,
                    )
                    last_metrics = m
                    if canc_s:
                        return _build_return(
                            False, False, True, last_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                        )

                cand_rank = float(m["full_dark_px"]) * 2.0 + float(m["full_area_px"]) + float(m["sharp_norm"]) * 40.0
                if cand_rank > best_score_rank:
                    best_score_rank = cand_rank
                    best_metrics = dict(m)

                if m["has_macro_target"]:
                    found = True
                    best_metrics = dict(m)
                    break

            if not found:
                # Return cleanly to clamped seed map pin when nothing was found
                if not _is_cancelled():
                    for ax_n, vel_n in (("X", xy_vel), ("Y", xy_vel), ("Z", z_vel)):
                        _p, _mv, aborted = _move_axis_safe(ax_n, seed_pos[ax_n], vel=vel_n, acc=18)
                        if aborted:
                            return _build_return(
                                False, False, True, best_metrics, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                            )
                self._log("info", f"Spiral Acquire [{obj_name}]: no macro target found in {steps_checked} stops")
                return _build_return(True, False, False, best_metrics, False, eff_step_x, eff_step_y)

            # 5) Found! Optional closed-loop centering via pan_by_screen_delta (up to 3 iterations) + fine Z-polish
            m_cur = dict(best_metrics)
            good_xyz = _read_xyz_live()
            best_x, best_y = good_xyz["X"], good_xyz["Y"]
            centered = False

            if center_target:
                prev_stalled = False
                for _c_iter in range(3):
                    if _is_cancelled():
                        return _build_return(
                            False, False, True, m_cur, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                        )
                    dx_n = 0.5 - float(m_cur["cx_n"])
                    dy_n = 0.5 - float(m_cur["cy_n"])
                    err_before = math.hypot(dx_n, dy_n)
                    if err_before <= 0.045:
                        break
                    # Refresh live snapshot before pan_by_screen_delta so its starting XY is exact
                    live_xy = _read_xyz_live()
                    with self._lock:
                        self._sync_xy_slide_observer({"X": live_xy["X"], "Y": live_xy["Y"]}, time.monotonic())
                    try:
                        pan_res = self.pan_by_screen_delta(dx_n, dy_n, backlash_comp=prev_stalled, stream=False)
                    except (StageLimitError, RuntimeError):
                        break

                    if pan_res.get("moved"):
                        tx_p = float(pan_res.get("target_x", live_xy["X"]))
                        ty_p = float(pan_res.get("target_y", live_xy["Y"]))
                        t_wait_end = time.monotonic() + 5.0
                        while time.monotonic() < t_wait_end:
                            if _is_cancelled():
                                return _build_return(
                                    False, False, True, m_cur, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                                )
                            px_l, mv_xl, cg_xl = self.stage.read_axis_live("X") if online_axes["X"] else (tx_p, False, False)
                            py_l, mv_yl, cg_yl = self.stage.read_axis_live("Y") if online_axes["Y"] else (ty_p, False, False)
                            if cg_xl or cg_yl:
                                break
                            if (not mv_xl) and (not mv_yl) and abs(px_l - tx_p) <= 0.35 and abs(py_l - ty_p) <= 0.35:
                                break
                            time.sleep(0.025)

                    fr_c, canc_c = _grab_fresh_frame(settle_s=0.05)
                    if canc_c or fr_c is None:
                        return _build_return(
                            False, False, True, m_cur, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                        )
                    m_new = score_macro_object_frame(fr_c, min_dark, min_area, min_sharp)

                    # Guard against overshooting the organism off-screen: roll back if lost
                    still_visible = (
                        int(m_new["full_area_px"]) >= int(0.35 * min_area)
                        or int(m_new["full_dark_px"]) >= int(0.35 * min_dark)
                    )
                    if not still_visible:
                        _move_axis_safe("X", best_x, vel=xy_vel, acc=18, tol_deg=0.30)
                        _move_axis_safe("Y", best_y, vel=xy_vel, acc=18, tol_deg=0.30)
                        fr_rb, canc_rb = _grab_fresh_frame(settle_s=0.04)
                        if canc_rb or fr_rb is None:
                            return _build_return(
                                False, False, True, m_cur, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                            )
                        m_cur = score_macro_object_frame(fr_rb, min_dark, min_area, min_sharp)
                        break

                    err_after = math.hypot(0.5 - float(m_new["cx_n"]), 0.5 - float(m_new["cy_n"]))
                    prev_stalled = bool(
                        pan_res.get("moved")
                        and err_after > 0.06
                        and ((err_before - err_after) < 0.35 * err_before)
                    )
                    m_cur = m_new
                    new_xy = _read_xyz_live()
                    best_x, best_y = new_xy["X"], new_xy["Y"]
                    if err_after <= 0.045:
                        break

            # Fine Z-polish right on the centered organism (strictly clamped & PWM-capped!)
            if z_half > 0.0 and online_axes["Z"] and not _is_cancelled():
                polish_half = min(8.0, max(3.0, 0.30 * z_half))
                cur_z, m_pol, _zl_p, canc_p = _z_lock_local(
                    cur_z,
                    half_span_deg=polish_half,
                    n_coarse=6,
                    do_refine=False,
                    keep_seed_if_empty=False,
                    extend_edge_steps=3,
                )
                if canc_p:
                    return _build_return(
                        False, False, True, m_cur, False, eff_step_x, eff_step_y, reason="cancelled_by_stop"
                    )
                if (
                    float(m_pol["sharp_norm"]) >= float(m_cur["sharp_norm"]) * 0.90
                    and (m_pol["has_macro_target"] or int(m_pol["full_area_px"]) >= int(0.50 * min_area))
                ):
                    m_cur = m_pol

            final_err = math.hypot(0.5 - float(m_cur["cx_n"]), 0.5 - float(m_cur["cy_n"]))
            centered = bool(center_target and final_err <= 0.12)
            res_out = _build_return(True, True, False, m_cur, centered, eff_step_x, eff_step_y)
            self._log(
                "ok",
                f"Spiral Acquire [{obj_name}] LOCKED in {steps_checked} stops -> "
                f"({res_out['landed_pos']['X']:+.2f}°, {res_out['landed_pos']['Y']:+.2f}°, {res_out['landed_pos']['Z']:+.1f}°) "
                f"d=({res_out['offset_from_seed_deg']['dx']:+.2f}°, {res_out['offset_from_seed_deg']['dy']:+.2f}°, "
                f"{res_out['offset_from_seed_deg']['dz']:+.1f}°) | S={m_cur['sharp_norm']:.1f} "
                f"dark={m_cur['full_dark_px']}px err={final_err:.3f}",
            )
            return res_out
        finally:
            try:
                self.stage.restore_axis_profiles(("X", "Y", "Z"))
            except Exception:
                pass
            with self._lock:
                self._focus_busy = False
                self._calibrating = prev_calibrating
                self._auto_record = prev_auto_record
            try:
                self.set_ai_control(prev_ai_active, prev_ai_task)
            except Exception:
                pass
            if prev_hold:
                try:
                    self.set_hold_focus(True)
                except Exception:
                    pass
            self._notify()

    def fine_focus_polish(
        self,
        span_deg: Optional[float] = None,
        step_deg: Optional[float] = None,
    ) -> dict:
        """Ultra-fine unidirectional +Z micro-focus polish with 3-frame median Vollath F4 + parabolic sub-step fit.

        Designed for razor-sharp waiting/filming locks: brackets current Z within +-4.4 deg in 0.8 deg steps
        (auto-scaled for 4x/40x/100x), eliminates gear backlash via +Z preload, and lands within +-0.4 deg of peak.
        """
        if not self.stage.get_status().get("connected"):
            raise RuntimeError("Stage is not connected.")
        if not self.camera.get_status().get("streaming"):
            raise RuntimeError("Camera is not streaming.")

        cal = self.stage.get_calibration()
        obj_name = cal.get("active_objective", "10x")
        if span_deg is None:
            span_deg = {"4x": 14.0, "10x": 4.4, "40x": 1.8, "100x": 1.0}.get(obj_name, 4.4)
        if step_deg is None:
            step_deg = {"4x": 2.5, "10x": 0.8, "40x": 0.35, "100x": 0.20}.get(obj_name, 0.8)

        pos0 = self.stage.get_positions_snapshot().get("Z")
        if pos0 is None:
            raise RuntimeError("Z axis position unavailable.")
        z_start = float(pos0)
        z_lo_lim, z_hi_lim, _ = self._resolve_z_sweep_bounds()
        lo = max(z_lo_lim + 2.0, z_start - float(span_deg))
        hi = min(z_hi_lim - 2.0, z_start + float(span_deg))
        if hi <= lo + step_deg:
            return {"ok": False, "z_deg": round(z_start, 2), "reason": "Insufficient Z range"}

        def _vollath_f4(bgr: np.ndarray) -> float:
            fh, fw = bgr.shape[:2]
            roi = bgr[int(fh * 0.12) : int(fh * 0.88), int(fw * 0.12) : int(fw * 0.88)]
            g = cv2.cvtColor(cv2.resize(roi, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float64)
            med = float(np.median(g))
            if med > 65.0 and float(np.mean(g < (med - 45.0))) >= 0.14:
                return 0.0
            gn = g - med
            return max(0.0, float(np.mean(gn[:, :-1] * gn[:, 1:]) - np.mean(gn[:, :-2] * gn[:, 2:])))

        def _wait_z(target: float, tol: float = 0.65, timeout_s: float = 8.0) -> float:
            t_end = time.monotonic() + timeout_s
            time.sleep(0.18)
            last_p = target
            while time.monotonic() < t_end:
                st = self.stage.get_status()
                z_ax = next((a for a in st.get("axes", []) if a.get("name") == "Z"), None)
                if z_ax:
                    last_p = float(z_ax.get("position_deg") or target)
                    if (not z_ax.get("moving")) and abs(last_p - target) <= tol:
                        break
                time.sleep(0.10)
            time.sleep(0.32)
            return last_p

        def _score_3frames() -> tuple[float, float]:
            f4s, shs = [], []
            last_seq = -1
            for _ in range(3):
                seq, _ts, fr = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.35)
                if fr is None:
                    continue
                last_seq = seq
                f4s.append(_vollath_f4(fr))
                shs.append(float(analyze_focus_frame(fr, objective=obj_name)["specimen_score"]))
            if not f4s:
                return 0.0, 0.0
            return float(np.median(f4s)), float(np.median(shs))

        t0 = time.monotonic()
        with self._lock:
            self._focus_busy = True
        self._notify()
        try:
            # Preload unidirectional +Z backlash flank (measured ~8.0 deg physical gear backlash + 4.0 deg margin)
            z_bl_pad = 12.0 if obj_name in ("4x", "10x") else 5.5
            z_pre = max(z_lo_lim + 1.0, lo - z_bl_pad)
            self.stage.move_abs("Z", round(z_pre, 2))
            _wait_z(z_pre, tol=1.5, timeout_s=6.0)

            pts: list[tuple[float, float, float, float]] = []
            zt = lo
            while zt <= hi + 0.02:
                self.stage.move_abs("Z", round(zt, 2))
                az = _wait_z(zt, tol=0.65, timeout_s=6.0)
                f4, sh = _score_3frames()
                comb = f4 * 55.0 + sh * 0.90
                pts.append((az, f4, sh, comb))
                zt += float(step_deg)

            # Boundary-following hill-climb: if sharpness is still rising at either edge of the fine
            # bracket (e.g. after fast quick_focus sweep lag), climb up to 18 steps upward (or 8 downward)
            # and stop the instant sharpness turns over — NEVER stop half-way up a rising focus peak!
            extra_up = 0
            while pts and extra_up < 18:
                cur_bi = max(range(len(pts)), key=lambda i: pts[i][3])
                if cur_bi >= len(pts) - 1 and pts[-1][0] < (z_hi_lim - 2.0 - float(step_deg)):
                    nxt_z = min(z_hi_lim - 2.0, pts[-1][0] + float(step_deg))
                    self.stage.move_abs("Z", round(nxt_z, 2))
                    az = _wait_z(nxt_z, tol=0.65, timeout_s=6.0)
                    f4, sh = _score_3frames()
                    pts.append((az, f4, sh, f4 * 55.0 + sh * 0.90))
                    hi = max(hi, az)
                    extra_up += 1
                else:
                    break
            extra_dn = 0
            while pts and extra_up == 0 and extra_dn < 8:
                cur_bi = max(range(len(pts)), key=lambda i: pts[i][3])
                if cur_bi == 0 and pts[0][0] > (z_lo_lim + 2.0 + float(step_deg)):
                    nxt_z = max(z_lo_lim + 2.0, pts[0][0] - float(step_deg))
                    self.stage.move_abs("Z", round(max(z_lo_lim + 1.0, nxt_z - 5.5), 2))
                    _wait_z(max(z_lo_lim + 1.0, nxt_z - 5.5), tol=1.5, timeout_s=4.0)
                    self.stage.move_abs("Z", round(nxt_z, 2))
                    az = _wait_z(nxt_z, tol=0.65, timeout_s=6.0)
                    f4, sh = _score_3frames()
                    pts.insert(0, (az, f4, sh, f4 * 55.0 + sh * 0.90))
                    lo = min(lo, az)
                    extra_dn += 1
                else:
                    break

            if not pts:
                return {"ok": False, "z_deg": round(z_start, 2)}

            best_i = max(range(len(pts)), key=lambda i: pts[i][3])
            best_z, best_f4, best_sh, best_comb = pts[best_i]
            # Parabolic sub-step peak interpolation when interior maximum
            if 0 < best_i < len(pts) - 1:
                _, _, _, yl = pts[best_i - 1]
                zc, _, _, yc = pts[best_i]
                _, _, _, yr = pts[best_i + 1]
                denom = yl - 2.0 * yc + yr
                if denom < -1e-6:
                    frac = float(np.clip(0.5 * (yl - yr) / denom, -0.45, 0.45))
                    best_z = float(np.clip(zc + frac * float(step_deg), lo, hi))

            # Empty water safety: if no meaningful optical signal, return cleanly to z_start
            if best_sh < 28.0 and best_f4 < 0.30:
                best_z = z_start

            # Unidirectional +Z preload & closed-loop verified landing (matches measured ~8 deg Z backlash!)
            z_fin_pre = max(z_lo_lim + 1.0, best_z - z_bl_pad)
            self.stage.move_abs("Z", round(z_fin_pre, 2))
            _wait_z(z_fin_pre, tol=1.5, timeout_s=6.0)
            self.stage.move_abs("Z", round(best_z, 2))
            landed_z = _wait_z(best_z, tol=0.55, timeout_s=6.0)
            f4_fin, sh_fin = _score_3frames()
            # Closed-loop landing recovery: if residual backlash left landed sharpness < 78% of sweep peak,
            # take up to 4 tiny +step_deg nudges while sharpness climbs so landing ALWAYS matches peak!
            if best_sh >= 60.0 and sh_fin < (best_sh * 0.78):
                for _nudge_i in range(4):
                    nxt_nz = min(z_hi_lim - 2.0, landed_z + float(step_deg))
                    if nxt_nz <= landed_z + 0.1:
                        break
                    self.stage.move_abs("Z", round(nxt_nz, 2))
                    az_n = _wait_z(nxt_nz, tol=0.55, timeout_s=4.5)
                    f4_n, sh_n = _score_3frames()
                    if (f4_n * 55.0 + sh_n * 0.90) > (f4_fin * 55.0 + sh_fin * 0.90):
                        landed_z, f4_fin, sh_fin = az_n, f4_n, sh_n
                        if sh_fin >= best_sh * 0.85:
                            break
                    else:
                        break
            elapsed = round(time.monotonic() - t0, 2)
            with self._lock:
                self._patrol_anchor_z = landed_z
                self._last_focus_time_s = elapsed
                self._log(
                    "ok",
                    f"Fine Focus polish ({elapsed:.1f}s) -> Z={landed_z:.2f}° (F4={f4_fin:.2f}, landed={sh_fin:.0f}, peak={best_sh:.0f})",
                )
            return {
                "ok": True,
                "z_deg": round(landed_z, 2),
                "f4": round(f4_fin, 2),
                "sharpness": round(sh_fin, 1),
                "peak_sharpness": round(best_sh, 1),
                "elapsed_s": elapsed,
                "samples": len(pts),
                "vision": self.get_status(),
            }
        finally:
            with self._lock:
                self._focus_busy = False
            self._notify()

    def quick_focus(self, sweep_vel: int = 38, span_deg: Optional[float] = None, full_range: bool = False) -> dict:
        """Trustworthy, camera-watched Quick Focus (Zero Blind Jumps):
          1. Direction-first local hill-climb right from current Z (±tiny_step probe -> smooth ramp -> +Z polish).
             Never jumps away when you are already close to focus!
          2. Outward camera-watched local bubble (safely -Z away from lens first, then unidirectional +Z),
             strictly bounded around current Z (±80° at 10x, ±25° at 40x, ±220° at 4x/5x).
             Works safely even when Z limits are unset or stale — NEVER chases far-away stale limits!
             Returns cleanly to start Z if no focal plane exists in the local bubble.
          3. Full-limit multi-plane sweep ONLY when explicitly requested (`full_range=True` / Shift+Click)
             and current Z is verified inside valid limits.
        """
        if not self.camera.get_status()["streaming"]:
            raise RuntimeError("Start the Server (OpenCV) camera feed before running Quick Focus.")
        if not self.stage.get_status()["connected"]:
            raise RuntimeError("Connect the U2D2 stage controller before running Quick Focus.")

        with self._lock:
            if self._focus_busy:
                raise RuntimeError("Autofocus sweep already in progress.")
            self._focus_busy = True
            was_hold = self._hold_focus_enabled
        if was_hold:
            self.set_hold_focus(False)

        t0 = time.monotonic()
        start_stop_gen = getattr(self.stage, "stop_generation", 0)
        try:
            st = self.stage.get_status()
            cal = st["calibration"]
            obj_name = cal["active_objective"]
            prof = get_objective_vision_profile(obj_name)
            cur_z, _mov, _trip = self.stage.read_axis_live("Z")
            min_sep = float(prof["min_peak_sep_deg"])

            # Objective-scaled safe local search radius around cur_z
            local_radius = (
                220.0 if obj_name == "4x"
                else (25.0 if obj_name == "40x" else (12.0 if obj_name == "100x" else 80.0))
            )
            if span_deg is not None and span_deg > 10.0:
                local_radius = min(float(span_deg) * 0.5, local_radius * 3.0)

            # Resolve objective Z limits + physical Crash Guard ceiling
            limits_stale = False
            try:
                lo, hi, obj_name = self._resolve_z_sweep_bounds()
            except Exception:
                lo, hi = cur_z - local_radius, cur_z + local_radius

            cg_ceil = getattr(self.stage, "z_crash_ceiling_deg", None)
            z_up_sign = int(cal.get("z_up_sign", 1))
            if (cur_z < lo - local_radius * 1.5) or (cur_z > hi + local_radius * 1.5):
                limits_stale = True
                if full_range:
                    raise RuntimeError(
                        f"Blocked Full-Range Focus: Z ({cur_z:+.0f}°) is far outside {obj_name} limits [{lo:+.0f}°, {hi:+.0f}°]. "
                        f"Clear or update {obj_name} Z limits first!"
                    )
                # Stay strictly inside a safe local bubble around cur_z (NEVER fly to stale limits!)
                bubble_lo = cur_z - local_radius
                bubble_hi = cur_z + local_radius
                if cg_ceil is not None:
                    if z_up_sign >= 0:
                        bubble_hi = min(bubble_hi, float(cg_ceil))
                    else:
                        bubble_lo = max(bubble_lo, float(cg_ceil))
                lo, hi = bubble_lo, bubble_hi
                self._log(
                    "warn",
                    f"Quick Focus: {obj_name} Z limits look stale relative to Z={cur_z:+.0f}° — staying strictly inside safe local bubble [{lo:+.0f}°, {hi:+.0f}°]",
                )
            else:
                bubble_lo = max(lo, cur_z - local_radius)
                bubble_hi = min(hi, cur_z + local_radius)
                if cg_ceil is not None:
                    if z_up_sign >= 0:
                        bubble_hi = min(bubble_hi, float(cg_ceil))
                    else:
                        bubble_lo = max(bubble_lo, float(cg_ceil))

            if bubble_hi <= bubble_lo + 1.5:
                raise RuntimeError(f"Safe Z focus bubble too narrow ({bubble_lo:+.1f}°..{bubble_hi:+.1f}°).")

            # ==================================================================
            # FULL-RANGE MODE (Shift+Click ONLY — verified inside valid limits)
            # ==================================================================
            if full_range:
                samples = self._run_z_sweep_pass(
                    lo, hi, cur_z, lo, hi, obj_name, max(int(sweep_vel), int(prof["full_vel"])),
                    early_stop_peak=False,
                )
                if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus cancelled by Stop.")
                peaks = extract_focus_peaks(samples, min_sep_deg=min_sep, max_peaks=6)
                if not peaks:
                    raise RuntimeError("No focus samples captured during full-range sweep.")
                best_z, best_s, peaks = self._select_best_bio_peak(
                    peaks, obj_name, lo, hi, max_candidates=4, dwell_frames=7, start_stop_gen=start_stop_gen
                )
                elapsed = round(time.monotonic() - t0, 2)
                if best_s >= 30.0:
                    self.stage.record_focus_sample(best_z, reset=True)
                with self._lock:
                    self._focus_peaks = peaks
                    self._focus_peak_idx = 0
                    self._z_profile = self._downsample_z_profile(samples)
                    self._last_focus_time_s = elapsed
                    self._hold_focus_sharpness = best_s
                    self._tilt_samples.clear()
                    self._tilt_slope = (0.0, 0.0)
                mov_n = int(peaks[0].get("moving_organisms", 0))
                life_tag = f" · {mov_n} live" if mov_n > 0 else ""
                self._log(
                    "ok",
                    f"Quick Focus [full] ({elapsed:.1f}s, {len(samples)} frames): {len(peaks)} plane(s) → Plane 1/{len(peaks)} Z={best_z:+.1f}° (Sharp {best_s:.0f}{life_tag})",
                )
                return {
                    "stage": "full",
                    "elapsed_s": elapsed,
                    "samples": len(samples),
                    "active_plane": 1,
                    "total_planes": len(peaks),
                    "z_deg": round(best_z, 2),
                    "sharpness": round(best_s, 1),
                    "moving_organisms": mov_n,
                    "confirmed_life": mov_n > 0,
                    "peaks": peaks,
                    "vision": self.get_status(),
                }

            # ==================================================================
            # STAGE 1: Direction-First Local Hill-Climb Right From `cur_z`
            # (Never jumps away if you can already see blurry shapes!)
            # ==================================================================
            tiny_step = float(prof["tiny_step_deg"])
            ramp_vel = min(int(prof["ramp_vel"]), 34)
            is_high_mag = obj_name in ("40x", "100x")
            z_bl = self._z_backlash_deg if not is_high_mag else min(self._z_backlash_deg, 6.0)
            safe_z_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))

            # Only run the -Z/+Z backlash preload if the Z axis did NOT already arrive moving +Z
            # (skips redundant coupler-slipping reversals when already on the +Z gear flank!).
            z_axes_map = getattr(self.stage, "_axes", None)
            last_z_dir = int(getattr(z_axes_map.get("Z"), "last_move_dir", 0)) if isinstance(z_axes_map, dict) and "Z" in z_axes_map else 0
            if is_high_mag and z_bl > 0.0 and last_z_dir <= 0:
                # Pre-load the +Z gear flank cleanly before Stage 1 probes!
                # Without this, arriving via a -Z hop leaves +tiny_step (1.0 deg) absorbed
                # inside the 5 deg backlash deadzone so +Z looks flat and quick_focus falsely
                # peak-locks 6-10 deg off focus!
                preload_s1 = max(bubble_lo, cur_z - (z_bl + 1.5))
                if preload_s1 < cur_z - 0.5:
                    self.stage.move_axis_and_wait(
                        "Z", preload_s1, profile_velocity=36, profile_acceleration=12,
                        goal_pwm=safe_z_pwm, timeout_s=4.5, tol_deg=1.2,
                    )
                    if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                        raise RuntimeError("Quick Focus cancelled by Stop.")
                    # Gentle low-acceleration +Z upward take-up cuts inertial torque on the Z coupler
                    # lifting the stage against gravity (prevents cumulative multi-hour coupler slip!).
                    self.stage.move_axis_and_wait(
                        "Z", cur_z, profile_velocity=20, profile_acceleration=6,
                        goal_pwm=safe_z_pwm, timeout_s=5.5, tol_deg=0.9,
                    )
                    if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                        raise RuntimeError("Quick Focus cancelled by Stop.")

            z0, s0, last_seq = self._measure_settled_sharpness(cur_z, None, vel=24)
            if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                raise RuntimeError("Quick Focus cancelled by Stop.")

            # Probe gently +probe_step and -probe_step (with -Z backlash take-up)
            probe_step = max(tiny_step, 1.8) if is_high_mag else tiny_step
            z_pos = min(bubble_hi, z0 + probe_step)
            z_neg = max(bubble_lo, z0 - (probe_step + z_bl))
            chosen_dir = 0
            hill_z, hill_s = z0, s0
            sa = sb = s0
            probed_pos = probed_neg = False

            if abs(z_pos - z0) >= 0.6:
                za_act, sa, last_seq = self._measure_settled_sharpness(z_pos, None, vel=24, last_seq=last_seq)
                probed_pos = True
                if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus cancelled by Stop.")
                if sa > max(s0 * 1.08, s0 + 8.0):
                    chosen_dir = 1
                    hill_z, hill_s = za_act, sa

            if chosen_dir == 0 and abs(z_neg - z0) >= 0.6:
                zb_act, sb, last_seq = self._measure_settled_sharpness(z_neg, None, vel=24, last_seq=last_seq)
                probed_neg = True
                if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus cancelled by Stop.")
                if sb > max(s0 * 1.08, s0 + 8.0):
                    chosen_dir = -1
                    hill_z, hill_s = zb_act, sb
            elif (
                (not is_high_mag)
                and chosen_dir == 1
                and sa < max(s0 * 1.45, 2200.0)
                and abs(z_neg - z0) >= 0.6
            ):
                # On 10x/4x, a mild +Z gain (<45% or <2200) can be a bright upper-glass bokeh shoulder; check -Z too!
                zb_act, sb, last_seq = self._measure_settled_sharpness(z_neg, None, vel=24, last_seq=last_seq)
                probed_neg = True
                if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus cancelled by Stop.")
                if sb > max(sa * 1.05, s0 * 1.08, s0 + 8.0):
                    chosen_dir = -1
                    hill_z, hill_s = zb_act, sb

            used_stage = ""
            peaks: list[dict] = []
            sample_count = 1 + int(probed_pos) + int(probed_neg)
            best_z, best_s = z0, s0

            if chosen_dir != 0:
                # Clear slope found! Smoothly ramp in ONLY the winning direction until peak roll-off, then polish!
                used_stage = "hill-climb"
                ramp_z, _ramp_s, last_seq = self._ramp_to_peak_z(
                    hill_z, hill_s, chosen_dir, local_radius, bubble_lo, bubble_hi, None,
                    climb_vel=ramp_vel, last_seq=last_seq,
                )
                if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus cancelled by Stop.")
                best_z, best_s = self._fine_polish_z(ramp_z, obj_name, bubble_lo, bubble_hi)
                peaks = [{"z_deg": round(best_z, 2), "sharpness": round(best_s, 1)}]
                sample_count += 12
                # If hill-climb only settled on a soft/barely-moved shoulder (or mild <2.4x gain over a bright
                # bokeh starting plane on 10x/4x), escalate cleanly into local-bubble to compare all planes!
                min_hill_s = 500.0 if is_high_mag else 320.0
                bokeh_shoulder = (not is_high_mag) and (
                    (s0 >= 250.0 and best_s < (s0 * 3.0) and abs(best_z - z0) < 28.0)
                    or (obj_name == "10x" and best_s < 1100.0 and abs(best_z - z0) < 28.0)
                )
                if (best_s < max(s0 * 1.35, min_hill_s) and abs(best_z - z0) < 12.0) or bokeh_shoulder:
                    chosen_dir = 0
                    used_stage = ""
            elif probed_pos and probed_neg and (
                s0 >= max((180.0 if is_high_mag else 30.0), max(sa, sb) * (1.15 if is_high_mag else 1.06))
                or (is_high_mag and s0 >= 55.0 and s0 >= max(sa, sb) * 1.35)
                or (s0 >= (600.0 if is_high_mag else 45.0) and s0 >= max(sa, sb) * 0.92)
            ):
                # Already right on top of a real focal peak/plateau -> polish right in place!
                used_stage = "peak-lock"
                best_z, best_s = self._fine_polish_z(z0, obj_name, bubble_lo, bubble_hi)
                peaks = [{"z_deg": round(best_z, 2), "sharpness": round(best_s, 1)}]
                sample_count += 4
                if best_s < (50.0 if is_high_mag else 30.0):
                    used_stage = ""
                    peaks = []

            if not used_stage:
                # ==================================================================
                # STAGE 2: Outward Camera-Watched Local Bubble (ZERO Blind Jumps!)
                # Pass A: Sweep safely DOWN (-Z, away from lens) cur_z -> bubble_lo.
                # Pass B: If no peak on way down, sweep unidirectionally UP (+Z) bubble_lo -> bubble_hi.
                # ==================================================================
                used_stage = "local-bubble"
                local_vel = min(int(prof["micro_vel"]), 30 if obj_name != "4x" else 44)
                cur_now, _m, trip_now = self.stage.read_axis_live("Z")
                if trip_now or getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus halted by Stop or Crash Guard.")

                all_samples: list[tuple[float, float]] = []
                down_samples: list[tuple[float, float]] = []
                up_samples: list[tuple[float, float]] = []
                # Sweep the FULL bounded local bubble cleanly (early_stop_peak=False) so a weak
                # out-of-focus dust speck or bubble edge NEVER aborts before discovering the true
                # biological plane! Pass A glides safely -Z away from lens, Pass B sweeps +Z.
                if cur_now > bubble_lo + 2.0:
                    down_samples, _hit_down = self._watched_z_glide(
                        cur_now, bubble_lo, bubble_lo, bubble_hi, obj_name, local_vel,
                        early_stop_peak=False, start_stop_gen=start_stop_gen,
                    )
                    all_samples.extend(down_samples)

                if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus cancelled by Stop.")

                cur_after_down, _m, trip_d = self.stage.read_axis_live("Z")
                if trip_d or getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus halted by Stop or Crash Guard.")
                if cur_after_down < bubble_hi - 2.0:
                    up_samples, _hit_up = self._watched_z_glide(
                        cur_after_down, bubble_hi, bubble_lo, bubble_hi, obj_name, local_vel,
                        early_stop_peak=False, start_stop_gen=start_stop_gen,
                    )
                    all_samples.extend(up_samples)

                if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Quick Focus cancelled by Stop.")

                # Prefer the clean unidirectional +Z sweep when it covers the bubble (>=8 samples)
                # so Z-gear backlash (~5 deg) between Pass A (-Z) and Pass B (+Z) never creates sawtooth peaks!
                peak_samples = up_samples if len(up_samples) >= 8 else all_samples
                sample_count += len(all_samples)
                with self._lock:
                    if peak_samples:
                        self._z_profile = self._downsample_z_profile(peak_samples)
                peaks = extract_focus_peaks(peak_samples, min_sep_deg=min_sep, max_peaks=6)
                peak_threshold = max(25.0, s0 * 1.08, s0 + 10.0)
                bg_floor = float(np.percentile([s for _, s in peak_samples], 25)) if len(peak_samples) >= 8 else 0.0
                # If we arrived ALREADY near a sharp clean-glass peak (e.g. s0=65 on freshly flushed water where
                # bokeh bg_floor=4.5 -> 14x contrast!), NEVER reject peaks[0]=65 just because 65 < s0+10!
                clean_glass_peak = bool(
                    peaks
                    and len(peak_samples) >= 8
                    and peaks[0]["sharpness"] >= max(35.0, bg_floor * 3.2)
                    and peaks[0]["sharpness"] >= s0 * 0.85
                )
                has_real_peak = bool(
                    peaks
                    and (
                        peaks[0]["sharpness"] >= peak_threshold
                        or clean_glass_peak
                        or (peaks[0]["sharpness"] >= (200.0 if is_high_mag else 50.0) and peaks[0]["sharpness"] >= s0 * 0.92)
                    )
                )

                if not has_real_peak:
                    # Nothing genuinely sharp inside the local bubble -> return quietly to start Z
                    # with unidirectional +Z backlash pre-load so return never lands 5 deg off focus!
                    cur_ret, _mr, _tr = self.stage.read_axis_live("Z")
                    if z_bl > 0.0 and cur_ret > (z0 + 0.5):
                        self.stage.move_axis_and_wait(
                            "Z", max(bubble_lo, z0 - (z_bl + 2.0)),
                            profile_velocity=34, profile_acceleration=10, goal_pwm=safe_z_pwm, timeout_s=4.5, tol_deg=1.2,
                        )
                    self.stage.move_axis_and_wait(
                        "Z", z0,
                        profile_velocity=20 if is_high_mag else 32,
                        profile_acceleration=6 if is_high_mag else 12,
                        goal_pwm=safe_z_pwm, timeout_s=6.5, tol_deg=1.0,
                    )
                    elapsed = round(time.monotonic() - t0, 2)
                    self._log(
                        "warn",
                        f"Quick Focus [{used_stage}] ({elapsed:.1f}s): no sharp plane within [{bubble_lo:+.0f}°, {bubble_hi:+.0f}°] (returned to Z={z0:+.1f}°)",
                    )
                    return {
                        "stage": f"{used_stage}-none",
                        "elapsed_s": elapsed,
                        "samples": sample_count,
                        "active_plane": 0,
                        "total_planes": 0,
                        "z_deg": round(z0, 2),
                        "sharpness": round(s0, 1),
                        "peaks": [],
                        "found": False,
                        "vision": self.get_status(),
                    }

                if len(peaks) >= 2:
                    best_z, best_s, peaks = self._select_best_bio_peak(
                        peaks, obj_name, bubble_lo, bubble_hi, max_candidates=3, dwell_frames=6, start_stop_gen=start_stop_gen
                    )
                else:
                    best_z, best_s = self._fine_polish_z(peaks[0]["z_deg"], obj_name, bubble_lo, bubble_hi)
                    peaks[0]["z_deg"] = round(best_z, 2)
                    peaks[0]["sharpness"] = round(best_s, 1)

            elapsed = round(time.monotonic() - t0, 2)
            if best_s >= 30.0 and not limits_stale:
                self.stage.record_focus_sample(best_z, reset=False)

            with self._lock:
                self._focus_peaks = peaks
                self._focus_peak_idx = 0
                self._last_focus_time_s = elapsed
                self._hold_focus_sharpness = best_s
                self._tilt_samples.clear()
                self._tilt_slope = (0.0, 0.0)

            self._log(
                "ok",
                f"Quick Focus [{used_stage}] ({elapsed:.1f}s, {sample_count} frames): {len(peaks)} plane(s) → Plane 1/{len(peaks)} Z={best_z:+.1f}° (Sharp {best_s:.0f})",
            )
            return {
                "stage": used_stage,
                "elapsed_s": elapsed,
                "samples": sample_count,
                "active_plane": 1,
                "total_planes": len(peaks),
                "z_deg": round(best_z, 2),
                "sharpness": round(best_s, 1),
                "peaks": peaks,
                "found": True,
                "vision": self.get_status(),
            }
        finally:
            with self._lock:
                self._focus_busy = False
            if was_hold:
                self.set_hold_focus(True)

    @staticmethod
    def _score_bio_dwell_frames(frames: list[np.ndarray], obj_name: str, sharp_s: float) -> dict:
        """Score a candidate focal plane by combining optical sharpness, multi-tile organism richness,
        bubble-glare rejection, and CONFIRMED localized living biological motion across a short dwell!
        """
        if not frames:
            return {
                "bio_score": 0.0,
                "moving_organisms": 0,
                "mover_sharpness": 0.0,
                "rich_tiles": 0,
                "saturated_frac": 0.0,
                "is_diffuser": False,
            }
        fm = analyze_focus_frame(frames[-1], objective=obj_name)
        if fm["is_diffuser"]:
            return {
                "bio_score": 0.0,
                "moving_organisms": 0,
                "mover_sharpness": 0.0,
                "rich_tiles": 0,
                "saturated_frac": float(fm["saturated_frac"]),
                "is_diffuser": True,
            }

        rich_tiles = int(fm["rich_tiles"])
        sat_frac = float(fm["saturated_frac"])
        moving_count = 0
        mover_sharp = 0.0

        if len(frames) >= 2:
            grays = [
                cv2.GaussianBlur(
                    cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (480, 270), interpolation=cv2.INTER_AREA),
                    (5, 5),
                    0,
                )
                for f in frames
            ]
            diff_acc = np.zeros_like(grays[0], dtype=np.float32)
            for k in range(1, len(grays)):
                diff_acc = np.maximum(diff_acc, cv2.absdiff(grays[k], grays[0]).astype(np.float32))
            d_med = float(np.median(diff_acc))
            d_mad = float(np.median(np.abs(diff_acc - d_med))) * 1.4826
            thr = max(7.0, d_med + 5.5 * max(0.5, d_mad))
            mb = (diff_acc >= thr).astype(np.uint8) * 255
            changed_frac = float(np.count_nonzero(mb)) / float(mb.size)
            if changed_frac < 0.20:
                mb = cv2.morphologyEx(mb, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                mb = cv2.morphologyEx(mb, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                cnts, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                movers = [c for c in cnts if 8.0 <= cv2.contourArea(c) <= 14000.0]
                moving_count = len(movers)
                if movers:
                    m_mask = np.zeros_like(mb)
                    cv2.drawContours(m_mask, movers, -1, 255, -1)
                    m_mask = cv2.dilate(m_mask, np.ones((5, 5), np.uint8))
                    gx_m = cv2.Sobel(grays[-1], cv2.CV_32F, 1, 0, ksize=3)
                    gy_m = cv2.Sobel(grays[-1], cv2.CV_32F, 0, 1, ksize=3)
                    mg2 = gx_m * gx_m + gy_m * gy_m
                    vals = mg2[m_mask > 0]
                    if vals.size:
                        mover_sharp = float(np.percentile(vals, 90))

        # Cap raw sharpness slightly so one blinding static bubble wall cannot infinitely dwarf
        # a teeming biological plane with 15-50 crisp living microbes!
        eff_sharp = max(float(sharp_s), float(fm["specimen_score"]))
        opt_score = min(eff_sharp, 4500.0) * (1.0 + min(0.85, rich_tiles / 24.0))
        if moving_count == 0 and sat_frac > 0.06 and rich_tiles <= 8:
            # Penalize glaring static air-bubble walls with zero living motion
            opt_score *= 0.45

        life_bonus = 0.0
        # Require genuinely crisp moving organisms (mover_sharp >= 400 and sharp plane >= 120)
        # so blurry out-of-focus swimming shadows never receive a false biological-plane lock bonus!
        if moving_count >= 1 and mover_sharp >= 400.0 and eff_sharp >= 120.0:
            life_bonus = 3500.0 + min(12, moving_count) * 450.0 + min(3000.0, mover_sharp * 0.45)

        return {
            "bio_score": round(float(opt_score + life_bonus), 1),
            "moving_organisms": int(moving_count),
            "mover_sharpness": round(float(mover_sharp), 1),
            "rich_tiles": int(rich_tiles),
            "saturated_frac": round(float(sat_frac), 4),
            "is_diffuser": False,
        }

    def _probe_plane_bio(
        self,
        target_z: float,
        obj_name: str,
        lo: float,
        hi: float,
        dwell_frames: int = 7,
        start_stop_gen: Optional[int] = None,
    ) -> dict:
        """Polish cleanly onto `target_z`, dwell ~0.4s capturing consecutive frames, and score biological richness + living motion."""
        stop_gen = getattr(self.stage, "stop_generation", 0) if start_stop_gen is None else start_stop_gen
        pz, sharp_s = self._fine_polish_z(target_z, obj_name, lo, hi)
        if getattr(self.stage, "stop_generation", 0) != stop_gen:
            raise RuntimeError("Bio-plane probe cancelled by Stop.")

        frames: list[np.ndarray] = []
        last_seq = -1
        for k in range(max(2, int(dwell_frames))):
            if getattr(self.stage, "stop_generation", 0) != stop_gen:
                raise RuntimeError("Bio-plane probe cancelled by Stop.")
            seq, _ts, frm = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.14)
            if frm is not None:
                frames.append(frm.copy())
                if seq >= 0:
                    last_seq = seq
            if k < dwell_frames - 1:
                time.sleep(0.035)

        bio = self._score_bio_dwell_frames(frames, obj_name, sharp_s)
        return {
            "z_deg": round(float(pz), 2),
            "sharpness": round(float(sharp_s), 1),
            **bio,
        }

    def _select_best_bio_peak(
        self,
        peaks: list[dict],
        obj_name: str,
        lo: float,
        hi: float,
        max_candidates: int = 3,
        dwell_frames: int = 7,
        start_stop_gen: Optional[int] = None,
    ) -> tuple[float, float, list[dict]]:
        """Evaluate candidate focal planes for living biological motion + multi-organism sharpness,
        pick the true biological plane, and return cleanly to it on the +Z flank."""
        stop_gen = getattr(self.stage, "stop_generation", 0) if start_stop_gen is None else start_stop_gen
        safe_z_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))
        n_eval = min(len(peaks), max(1, int(max_candidates)))

        # Sort candidate visits from low Z -> high Z to minimize backlash reversals during probing!
        visit_indices = sorted(range(n_eval), key=lambda idx: float(peaks[idx]["z_deg"]))
        evaluated: list[dict] = []
        for idx in visit_indices:
            if getattr(self.stage, "stop_generation", 0) != stop_gen:
                raise RuntimeError("Autofocus cancelled by Stop.")
            ev = self._probe_plane_bio(
                float(peaks[idx]["z_deg"]),
                obj_name,
                lo,
                hi,
                dwell_frames=dwell_frames,
                start_stop_gen=stop_gen,
            )
            evaluated.append(ev)

        evaluated.sort(key=lambda p: (float(p.get("bio_score", 0.0)), float(p.get("sharpness", 0.0))), reverse=True)
        winner = evaluated[0]
        win_z = float(winner["z_deg"])
        win_s = float(winner["sharpness"])

        # Return cleanly to the winning plane with unidirectional +Z anti-backlash approach if we aren't already parked there
        cur_z, _m, _tr = self.stage.read_axis_live("Z")
        if abs(cur_z - win_z) > 1.2:
            pre_drop = (self._z_backlash_deg + 3.0) if self._z_backlash_deg > 0.0 else 0.0
            if pre_drop > 0.0 and cur_z > (win_z - pre_drop + 1.0):
                pre_t = max(lo, win_z - pre_drop)
                hop_to = max(5.0, abs(pre_t - cur_z) / 22.0 + 3.5)
                self.stage.move_axis_and_wait(
                    "Z",
                    pre_t,
                    profile_velocity=52,
                    profile_acceleration=18,
                    goal_pwm=safe_z_pwm,
                    timeout_s=hop_to,
                    tol_deg=1.2,
                )
            cur_z2, _m2, _tr2 = self.stage.read_axis_live("Z")
            win_to = max(5.0, abs(win_z - cur_z2) / 18.0 + 3.5)
            win_z = self.stage.move_axis_and_wait(
                "Z",
                win_z,
                profile_velocity=36 if abs(win_z - cur_z2) > 25.0 else 26,
                profile_acceleration=14,
                goal_pwm=safe_z_pwm,
                timeout_s=win_to,
                tol_deg=0.65,
            )
            winner["z_deg"] = round(float(win_z), 2)

        ordered_peaks = evaluated + list(peaks[n_eval:])
        return float(win_z), float(win_s), ordered_peaks

    def find_bio_plane(self, sweep_vel: int = 38) -> dict:
        """Autonomous Biological Plane Finder: sweeps the objective's safe Z channel, discovers all
        distinct focal planes (top glass, bubbles, mid-water, bottom glass), dwells briefly on each
        candidate to check for CONFIRMED living microbial motion + crisp multi-organism density,
        locks cleanly onto the true biological plane, and memorizes it as the active focal band!
        """
        if not self.camera.get_status()["streaming"]:
            raise RuntimeError("Start the Server (OpenCV) camera feed before running Find Bio Plane.")
        if not self.stage.get_status()["connected"]:
            raise RuntimeError("Connect the U2D2 stage controller before running Find Bio Plane.")

        with self._lock:
            if self._focus_busy:
                raise RuntimeError("Autofocus sweep already in progress.")
            self._focus_busy = True
            was_hold = self._hold_focus_enabled
        if was_hold:
            self.set_hold_focus(False)

        t0 = time.monotonic()
        start_stop_gen = getattr(self.stage, "stop_generation", 0)
        try:
            st = self.stage.get_status()
            cal = st["calibration"]
            obj_name = cal["active_objective"]
            prof = get_objective_vision_profile(obj_name)
            cur_z, _mov, _trip = self.stage.read_axis_live("Z")
            min_sep = float(prof["min_peak_sep_deg"])

            wide_radius = (
                360.0 if obj_name == "4x"
                else (45.0 if obj_name == "40x" else (22.0 if obj_name == "100x" else 180.0))
            )
            limits_stale = False
            try:
                lo, hi, obj_name = self._resolve_z_sweep_bounds()
            except Exception:
                lo, hi = cur_z - wide_radius, cur_z + wide_radius
                limits_stale = True

            cg_ceil = getattr(self.stage, "z_crash_ceiling_deg", None)
            z_up_sign = int(cal.get("z_up_sign", 1))
            if (cur_z < lo - wide_radius * 1.2) or (cur_z > hi + wide_radius * 1.2):
                limits_stale = True
                lo = cur_z - wide_radius
                hi = cur_z + wide_radius
            if cg_ceil is not None:
                if z_up_sign >= 0:
                    hi = min(hi, float(cg_ceil))
                else:
                    lo = max(lo, float(cg_ceil))

            if hi <= lo + 4.0:
                raise RuntimeError(f"Safe Z bio-plane sweep range too narrow ({lo:+.1f}°..{hi:+.1f}°).")

            eff_vel = min(max(int(sweep_vel), 52), 56) if obj_name not in ("40x", "100x") else min(int(sweep_vel), 22)
            samples = self._run_z_sweep_pass(
                lo, hi, cur_z, lo, hi, obj_name, eff_vel, early_stop_peak=False
            )
            if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                raise RuntimeError("Find Bio Plane cancelled by Stop.")

            peaks = extract_focus_peaks(samples, min_sep_deg=min_sep, max_peaks=5)
            if not peaks:
                safe_z_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))
                self.stage.move_axis_and_wait(
                    "Z", cur_z, profile_velocity=48, profile_acceleration=16, goal_pwm=safe_z_pwm, timeout_s=10.0, tol_deg=1.5
                )
                elapsed = round(time.monotonic() - t0, 2)
                self._log("warn", f"Find Bio Plane ({elapsed:.1f}s): no distinct focal planes found in [{lo:+.0f}°, {hi:+.0f}°]")
                return {
                    "stage": "bio-plane-none",
                    "elapsed_s": elapsed,
                    "samples": len(samples),
                    "active_plane": 0,
                    "total_planes": 0,
                    "z_deg": round(cur_z, 2),
                    "sharpness": 0.0,
                    "moving_organisms": 0,
                    "confirmed_life": False,
                    "found": False,
                    "peaks": [],
                    "vision": self.get_status(),
                }

            best_z, best_s, ranked = self._select_best_bio_peak(
                peaks, obj_name, lo, hi, max_candidates=3, dwell_frames=6, start_stop_gen=start_stop_gen
            )
            winner = ranked[0]
            mov_n = int(winner.get("moving_organisms", 0))
            rich_n = int(winner.get("rich_tiles", 0))
            confirmed_life = mov_n > 0 and float(winner.get("mover_sharpness", 0.0)) >= 400.0 and best_s >= 120.0
            elapsed = round(time.monotonic() - t0, 2)

            if best_s >= 30.0 and not limits_stale:
                self.stage.record_focus_sample(best_z, reset=True)
                try:
                    self.stage.memorize_objective_focus(include_parcentric_xy=False)
                except Exception:
                    pass

            with self._lock:
                self._focus_peaks = ranked
                self._focus_peak_idx = 0
                self._z_profile = self._downsample_z_profile(samples)
                self._last_focus_time_s = elapsed
                self._hold_focus_sharpness = best_s
                self._tilt_samples.clear()
                self._tilt_slope = (0.0, 0.0)

            life_str = f"{mov_n} moving microbes" if confirmed_life else f"{rich_n} textured tiles (static)"
            self._log(
                "ok",
                f"Bio Plane Lock ({elapsed:.1f}s, {len(ranked)} plane(s)): Z={best_z:+.1f}° · Sharp {best_s:.0f} · {life_str}",
            )
            return {
                "stage": "bio-plane",
                "elapsed_s": elapsed,
                "samples": len(samples),
                "active_plane": 1,
                "total_planes": len(ranked),
                "z_deg": round(best_z, 2),
                "sharpness": round(best_s, 1),
                "moving_organisms": mov_n,
                "rich_tiles": rich_n,
                "confirmed_life": confirmed_life,
                "found": True,
                "peaks": ranked,
                "vision": self.get_status(),
            }
        except Exception as exc:
            self._log("error", f"Find Bio Plane failed: {exc}")
            raise
        finally:
            with self._lock:
                self._focus_busy = False
            if was_hold:
                self.set_hold_focus(True)

    def discover_objective_planes(
        self,
        ref_objective: str = "10x",
        hard_ceiling_offset_deg: float = 350.0,
        hard_ceiling_z_deg: Optional[float] = None,
        check_below_deg: float = 0.0,
        coarse_step_deg: Optional[float] = None,
        fine_step_deg: Optional[float] = None,
        ultra_fine: bool = True,
        ultra_fine_step_deg: Optional[float] = None,
        min_wall_sep_deg: Optional[float] = None,
        max_fine_span_deg: Optional[float] = None,
        max_load_pct: float = 14.0,
        goal_pwm: int = 190,
        safety_retract_deg: float = 220.0,
        apply_limits: bool = True,
        seed_xy_matrix: bool = True,
        force_seed_xy_matrix: bool = False,
        settle_s: float = 0.06,
    ) -> dict:
        """Carousel-ready guarded autonomous objective Z-discovery & soft-limit auto-calibration.

        Three independent collision-prevention layers (strictly sign-invariant across z_up_sign = +1 / -1):
          1. Hard geometric ceiling derived from ref_objective's memorized parfocal_z_deg +
             z_up_sign * hard_ceiling_offset_deg (default 10x + 350 deg) — NEVER crawls past it.
          2. Low-torque PWM cap (goal_pwm <= 200) + real-time servo load monitoring
             (abs(load_pct) > max_load_pct, default 14%, OR crash_guard_tripped) -> IMMEDIATE abort
             and safety retract (-z_up_sign * safety_retract_deg, default 220 deg away from lens).
          3. Optical closed-loop multi-stage crawl (optional zero-risk away-from-lens check ->
             guarded coarse crawl -> fine crawl -> optional ultra-fine wall peak extraction) using
             lighting-normalized DoG (sigma=1.5 vs 6.0) + analyze_focus_frame so brightness ramps
             never fool detection. Atomically persists conservative per-objective Z limits without
             ever setting the lens-side limit closer than verified contact-free Z.
        """
        if not self.camera.get_status()["streaming"]:
            raise RuntimeError("Start the Server (OpenCV) camera feed before running Objective Discovery.")
        if not self.stage.get_status()["connected"]:
            raise RuntimeError("Connect the U2D2 stage controller before running Objective Discovery.")

        with self._lock:
            if self._focus_busy:
                raise RuntimeError("Autofocus or discovery sweep already in progress.")
            self._focus_busy = True
            was_hold = self._hold_focus_enabled
        if was_hold:
            self.set_hold_focus(False)

        t0 = time.monotonic()
        start_stop_gen = getattr(self.stage, "stop_generation", 0)
        aborted = False
        retracted = False
        retract_z_deg: Optional[float] = None
        abort_reason: Optional[str] = None

        try:
            st = self.stage.get_status()
            cal = st["calibration"]
            obj_name = str(cal.get("active_objective", "40x"))
            objectives_map = cal.get("objectives") or {}
            dprof = DISCOVERY_OBJECTIVE_PROFILES.get(obj_name, DISCOVERY_OBJECTIVE_PROFILES["40x"])

            # Strictly respect z_up_sign (+1: +Z moves stage UP toward lens; -1: -Z moves stage UP toward lens)
            up_dir = 1 if int(cal.get("z_up_sign", 1)) >= 0 else -1
            away_dir = -up_dir

            def _min_toward_lens(*zs: float) -> float:
                """Return the safest (furthest from lens) Z value among zs."""
                return min(zs) if up_dir >= 0 else max(zs)

            def _max_toward_lens(*zs: float) -> float:
                """Return the closest-to-lens Z value among zs."""
                return max(zs) if up_dir >= 0 else min(zs)

            def _clamp_not_past_ceiling(z_val: float, ceil_z: float) -> float:
                return min(z_val, ceil_z) if up_dir >= 0 else max(z_val, ceil_z)

            def _is_past_ceiling(z_val: float, ceil_z: float, eps: float = 1e-6) -> bool:
                return (up_dir * (z_val - ceil_z)) > eps

            eff_pwm = max(120, min(200, int(goal_pwm)))
            eff_max_load = max(5.0, min(25.0, float(max_load_pct)))
            eff_retract = max(40.0, abs(float(safety_retract_deg)))
            eff_coarse_step = max(10.0, float(coarse_step_deg if coarse_step_deg is not None else dprof["coarse_step_deg"]))
            eff_fine_step = max(4.0, float(fine_step_deg if fine_step_deg is not None else dprof["fine_step_deg"]))
            eff_uf_step = max(2.0, float(ultra_fine_step_deg if ultra_fine_step_deg is not None else dprof["ultra_fine_step_deg"]))
            eff_min_wall_sep = max(10.0, float(min_wall_sep_deg if min_wall_sep_deg is not None else dprof["min_wall_sep_deg"]))
            eff_max_fine_span = max(40.0, float(max_fine_span_deg if max_fine_span_deg is not None else dprof["max_fine_span_deg"]))
            eff_check_below = max(0.0, float(check_below_deg))
            eff_settle = max(0.0, float(settle_s))

            coarse_vel = int(dprof["coarse_vel"])
            fine_vel = int(dprof["fine_vel"])
            uf_vel = int(dprof["ultra_fine_vel"])

            def _read_z_safety() -> tuple[float, bool, float, bool, int]:
                if hasattr(self.stage, "read_axis_telemetry"):
                    tel = self.stage.read_axis_telemetry("Z")
                    return (
                        float(tel["position_deg"]),
                        bool(tel["moving"]),
                        float(tel.get("load_pct", 0.0)),
                        bool(tel.get("crash_guard_tripped", False)),
                        int(tel.get("hw_error", 0)),
                    )
                pos_v, mov_v, trip_v = self.stage.read_axis_live("Z")
                load_v = 0.0
                hw_v = 0
                try:
                    st_now = self.stage.get_status()
                    ax_d = next((a for a in st_now.get("axes", []) if a.get("name") == "Z"), None)
                    if ax_d is not None:
                        load_v = float(ax_d.get("load_pct", 0.0) or 0.0)
                        hw_v = int(ax_d.get("hw_error", 0) or 0)
                except Exception:
                    pass
                return float(pos_v), bool(mov_v), load_v, bool(trip_v), hw_v

            def _last_move_peak_load() -> float:
                if hasattr(self.stage, "get_last_move_peak_load_pct"):
                    try:
                        return float(self.stage.get_last_move_peak_load_pct("Z"))
                    except Exception:
                        return 0.0
                return 0.0

            def _is_cancelled() -> bool:
                return getattr(self.stage, "stop_generation", 0) != start_stop_gen

            # Layer 1: Resolve Hard Geometric Ceiling (NEVER crawl blindly without one!)
            if hard_ceiling_z_deg is not None:
                hard_ceiling_z = float(hard_ceiling_z_deg)
            else:
                ref_entry = objectives_map.get(ref_objective) or {}
                ref_parfocal = ref_entry.get("parfocal_z_deg")
                if ref_parfocal is None:
                    raise RuntimeError(
                        f"Cannot determine hard geometric ceiling: reference objective {ref_objective!r} has no memorized "
                        f"parfocal_z_deg and no explicit hard_ceiling_z_deg was provided."
                    )
                hard_ceiling_z = float(ref_parfocal) + up_dir * abs(float(hard_ceiling_offset_deg))

            cg_ceil = getattr(self.stage, "z_crash_ceiling_deg", None)
            if cg_ceil is not None:
                hard_ceiling_z = _min_toward_lens(hard_ceiling_z, float(cg_ceil))

            start_z, _mov0, start_load, start_tripped, start_hw = _read_z_safety()
            max_observed_load = abs(start_load)
            max_verified_safe_z = start_z
            all_samples: list[dict] = []
            last_frame_seq = -1

            def _make_result(
                *,
                found: bool,
                z_deg: float,
                sharpness: float = 0.0,
                peaks: Optional[list[dict]] = None,
                walls_z: Optional[list[float]] = None,
                reached_hard_ceiling: bool = False,
                limits_applied: bool = False,
                applied_limits: Optional[dict] = None,
                xy_seeded: bool = False,
                xy_seed_source: Optional[str] = None,
            ) -> dict:
                pks = peaks or []
                wz = walls_z or []
                wall_sep = round(abs(wz[-1] - wz[0]), 2) if len(wz) >= 2 else 0.0
                return {
                    "found": found,
                    "aborted": aborted,
                    "abort_reason": abort_reason,
                    "retracted": retracted,
                    "retract_z_deg": round(retract_z_deg, 2) if retract_z_deg is not None else None,
                    "objective": obj_name,
                    "ref_objective": ref_objective,
                    "z_up_sign": up_dir,
                    "start_z_deg": round(start_z, 2),
                    "hard_ceiling_z_deg": round(hard_ceiling_z, 2),
                    "reached_hard_ceiling": reached_hard_ceiling,
                    "max_verified_safe_z_deg": round(max_verified_safe_z, 2),
                    "max_observed_load_pct": round(max_observed_load, 2),
                    "goal_pwm_used": eff_pwm,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "samples": len(all_samples),
                    "z_deg": round(float(z_deg), 2),
                    "sharpness": round(float(sharpness), 2),
                    "peaks": pks,
                    "wall_count": len(wz),
                    "walls_z_deg": [round(float(v), 2) for v in wz],
                    "wall_separation_deg": wall_sep,
                    "limits_applied": limits_applied,
                    "applied_limits": applied_limits,
                    "xy_matrix_seeded": xy_seeded,
                    "xy_matrix_seed_source": xy_seed_source,
                    "vision": self.get_status(),
                }

            def _move_stage_z(
                target_deg: float,
                vel: int,
                acc: int = 16,
                pwm: Optional[int] = None,
                load_guard: Optional[float] = None,
                on_tick: Optional[Callable[[float, float], bool]] = None,
                tol: float = 1.5,
                timeout: float = 10.0,
            ) -> float:
                kwargs: dict = {
                    "profile_velocity": vel,
                    "profile_acceleration": acc,
                    "goal_pwm": pwm,
                    "tol_deg": tol,
                    "timeout_s": timeout,
                }
                if load_guard is not None:
                    kwargs["max_load_pct"] = load_guard
                if on_tick is not None:
                    kwargs["on_tick"] = on_tick
                try:
                    return float(self.stage.move_axis_and_wait("Z", target_deg, **kwargs))
                except TypeError:
                    # Graceful compatibility with simplified mock stage objects in tests
                    kwargs.pop("max_load_pct", None)
                    kwargs.pop("on_tick", None)
                    return float(self.stage.move_axis_and_wait("Z", target_deg, **kwargs))

            def _emergency_retract(cur_pos: float, reason: str, peak_load: float) -> float:
                nonlocal aborted, retracted, retract_z_deg, abort_reason
                aborted = True
                abort_reason = reason
                target_ret = cur_pos + away_dir * eff_retract
                try:
                    landed = _move_stage_z(
                        target_ret,
                        vel=max(coarse_vel, 60),
                        acc=24,
                        pwm=min(280, int(getattr(self.stage, "_z_pwm_cap", 280))),
                        load_guard=None,
                        tol=2.0,
                        timeout=8.0,
                    )
                    retracted = True
                    retract_z_deg = landed
                except Exception:
                    retracted = False
                    retract_z_deg = cur_pos
                self._log(
                    "warn",
                    f"Objective Discovery [{obj_name}] ABORTED ({reason}, peak load {peak_load:.1f}%) "
                    f"→ safety retract {eff_retract:.0f}° away from lens to Z={retract_z_deg:+.1f}°",
                )
                return float(retract_z_deg)

            def _grab_sample(z_pos: float, load_val: float, phase: str) -> dict:
                nonlocal last_frame_seq
                if eff_settle > 0.0:
                    time.sleep(eff_settle)
                seq, _ts, bgr = self.camera.wait_for_bgr_frame(last_frame_seq, timeout_s=0.35)
                if bgr is None:
                    seq, _ts, bgr = self.camera.get_latest_bgr()
                if bgr is None:
                    raise RuntimeError("No live camera frame available during Objective Discovery.")
                last_frame_seq = seq
                metrics = analyze_discovery_frame(bgr, objective=obj_name)
                rec = {
                    "z_deg": round(float(z_pos), 2),
                    "score": float(metrics["score"]),
                    "dog_score": float(metrics["dog_score"]),
                    "dog_p995": float(metrics["dog_p995"]),
                    "dog_e": float(metrics["dog_e"]),
                    "dog_norm_p995": float(metrics["dog_norm_p995"]),
                    "dog_norm_e": float(metrics["dog_norm_e"]),
                    "bokeh_p995": float(metrics["bokeh_p995"]),
                    "bokeh_norm_p995": float(metrics["bokeh_norm_p995"]),
                    "has_bokeh": bool(metrics["has_bokeh"]),
                    "specimen_score": float(metrics["specimen_score"]),
                    "mean_luma": float(metrics["mean_luma"]),
                    "is_diffuser": bool(metrics["is_diffuser"]),
                    "uniform_noise_only": bool(metrics["uniform_noise_only"]),
                    "load_pct": round(float(load_val), 2),
                    "phase": phase,
                }
                all_samples.append(rec)
                with self._lock:
                    self._hold_focus_sharpness = rec["score"]
                return rec

            def _has_structure(sample: dict, quiet_bg: float, allow_bokeh: bool = False) -> bool:
                if sample.get("uniform_noise_only"):
                    return False
                if allow_bokeh and sample.get("has_bokeh"):
                    return True
                sc = float(sample["score"])
                spec = float(sample["specimen_score"])
                p995 = float(sample["dog_p995"])
                norm_p = float(sample["dog_norm_p995"])
                norm_e = float(sample["dog_norm_e"])
                return bool(
                    sc >= max(32.0, quiet_bg * 2.4 + 18.0)
                    or spec >= 45.0
                    or (norm_p >= 0.065 and p995 >= 3.2)
                    or (norm_e >= 0.025 and p995 >= 3.2)
                )

            def _guarded_move(
                target_z: float,
                vel: int,
                acc: int = 16,
                tol: float = 1.5,
                on_tick: Optional[Callable[[float, float], bool]] = None,
            ) -> tuple[float, float, bool]:
                """Execute one strictly ceiling-clamped, low-torque, load-monitored Z step.

                Returns (landed_z, load_pct, ok). On safety violation, immediately retracts away from lens!
                """
                nonlocal max_observed_load, max_verified_safe_z, aborted, abort_reason
                if _is_cancelled():
                    aborted = True
                    abort_reason = "cancelled"
                    return start_z, 0.0, False

                pos_pre, _m_pre, load_pre, trip_pre, hw_pre = _read_z_safety()
                max_observed_load = max(max_observed_load, abs(load_pre))
                if hw_pre != 0:
                    ret_z = _emergency_retract(pos_pre, "hw_error", abs(load_pre))
                    return ret_z, load_pre, False
                if trip_pre:
                    ret_z = _emergency_retract(pos_pre, "crash_guard", abs(load_pre))
                    return ret_z, load_pre, False
                if abs(load_pre) > eff_max_load:
                    ret_z = _emergency_retract(pos_pre, "load_spike", abs(load_pre))
                    return ret_z, load_pre, False

                # Enforce hard geometric ceiling on any move toward the lens
                cmd_z = float(target_z)
                if up_dir * (cmd_z - pos_pre) > 0.05:
                    cmd_z = _clamp_not_past_ceiling(cmd_z, hard_ceiling_z)
                if up_dir * (cmd_z - pos_pre) > 0.05 and _is_past_ceiling(cmd_z, hard_ceiling_z):
                    cmd_z = hard_ceiling_z

                _move_stage_z(
                    cmd_z,
                    vel=vel,
                    acc=acc,
                    pwm=eff_pwm,
                    load_guard=eff_max_load,
                    on_tick=on_tick,
                    tol=tol,
                    timeout=10.0,
                )

                if _is_cancelled():
                    aborted = True
                    abort_reason = "cancelled"
                    pos_c, _mc, lc, _tc, _hc = _read_z_safety()
                    return pos_c, lc, False

                pos_post, _m_post, load_post, trip_post, hw_post = _read_z_safety()
                peak_l = max(abs(load_post), _last_move_peak_load())
                max_observed_load = max(max_observed_load, peak_l)

                if hw_post != 0:
                    ret_z = _emergency_retract(pos_post, "hw_error", peak_l)
                    return ret_z, peak_l, False
                if peak_l > eff_max_load:
                    ret_z = _emergency_retract(pos_post, "load_spike", peak_l)
                    return ret_z, peak_l, False
                if trip_post:
                    ret_z = _emergency_retract(pos_post, "crash_guard", peak_l)
                    return ret_z, peak_l, False

                max_verified_safe_z = _max_toward_lens(max_verified_safe_z, pos_post)
                return pos_post, load_post, True

            # Pre-flight safety checks
            if start_hw != 0:
                ret_z = _emergency_retract(start_z, "hw_error", abs(start_load))
                return _make_result(found=False, z_deg=ret_z)
            if start_tripped:
                ret_z = _emergency_retract(start_z, "crash_guard", abs(start_load))
                return _make_result(found=False, z_deg=ret_z)
            if abs(start_load) > eff_max_load:
                ret_z = _emergency_retract(start_z, "load_spike", abs(start_load))
                return _make_result(found=False, z_deg=ret_z)
            if _is_past_ceiling(start_z, hard_ceiling_z, eps=1.0):
                aborted = True
                abort_reason = "start_past_hard_ceiling"
                self._log(
                    "warn",
                    f"Objective Discovery [{obj_name}] refused: start Z={start_z:+.1f}° is already past hard ceiling "
                    f"{hard_ceiling_z:+.1f}° (z_up_sign={up_dir:+d}). Retract Z away from lens first!",
                )
                return _make_result(found=False, z_deg=start_z, reached_hard_ceiling=True)

            # Capture starting baseline
            base_sample = _grab_sample(start_z, start_load, phase="baseline")
            quiet_scores: list[float] = [base_sample["score"]] if base_sample["score"] < 28.0 else [0.0]

            def _quiet_bg() -> float:
                return float(np.median(quiet_scores)) if quiet_scores else 0.0

            detected_z: Optional[float] = None
            prev_quiet_z: float = start_z
            cur_z = start_z
            reached_ceiling = False

            if _has_structure(base_sample, 0.0, allow_bokeh=True):
                detected_z = start_z
                prev_quiet_z = start_z + away_dir * eff_coarse_step

            # ------------------------------------------------------------------
            # PHASE 1: Optional zero-risk away-from-lens check (ONLY moves away!)
            # Runs whenever check_below_deg > 0 so even if start_z sits inside the
            # upper wall's bokeh we safely step AWAY until below the entire band!
            # ------------------------------------------------------------------
            if eff_check_below > 1.0:
                below_target_limit = start_z + away_dir * eff_check_below
                below_hit_z: Optional[float] = detected_z
                below_quiet_after_hit = 0
                probe_z = start_z
                while abs(probe_z - below_target_limit) > 1.0:
                    step_dest = probe_z + away_dir * eff_coarse_step
                    if away_dir * (step_dest - below_target_limit) > 0.0:
                        step_dest = below_target_limit
                    landed_z, load_v, ok = _guarded_move(step_dest, vel=coarse_vel, acc=18)
                    if not ok:
                        return _make_result(found=False, z_deg=landed_z)
                    smp = _grab_sample(landed_z, load_v, phase="check_below")
                    cur_z = landed_z
                    if _has_structure(smp, _quiet_bg(), allow_bokeh=True):
                        below_hit_z = landed_z
                        below_quiet_after_hit = 0
                    else:
                        if smp["score"] < 28.0:
                            quiet_scores.append(smp["score"])
                        if below_hit_z is not None:
                            below_quiet_after_hit += 1
                            if below_quiet_after_hit >= 2:
                                prev_quiet_z = landed_z
                                break
                    if abs(landed_z - probe_z) < 1.0:
                        break
                    probe_z = landed_z

                if below_hit_z is not None:
                    detected_z = below_hit_z
                    prev_quiet_z = cur_z
                else:
                    # Return cleanly to start_z before upward coarse crawl
                    landed_z, _lv, ok = _guarded_move(start_z, vel=coarse_vel, acc=18)
                    if not ok:
                        return _make_result(found=False, z_deg=landed_z)
                    cur_z = landed_z

            # ------------------------------------------------------------------
            # PHASE 2: Guarded coarse crawl toward lens (strictly <= hard_ceiling_z)
            # ------------------------------------------------------------------
            if detected_z is None:
                mid_step_hit: dict[str, Optional[float]] = {"z": None}
                last_tick_seq = last_frame_seq

                def _coarse_watch_tick(pos_now: float, _load_now: float) -> bool:
                    nonlocal last_tick_seq
                    seq_t, _ts_t, bgr_t = self.camera.get_latest_bgr()
                    if bgr_t is None or seq_t == last_tick_seq:
                        return False
                    last_tick_seq = seq_t
                    m_t = analyze_discovery_frame(bgr_t, objective=obj_name)
                    if _has_structure(m_t, _quiet_bg(), allow_bokeh=True):
                        mid_step_hit["z"] = pos_now
                        return True
                    return False

                while True:
                    if abs(cur_z - hard_ceiling_z) <= 1.0 or _is_past_ceiling(cur_z, hard_ceiling_z, eps=0.0):
                        reached_ceiling = True
                        break
                    next_z = _clamp_not_past_ceiling(cur_z + up_dir * eff_coarse_step, hard_ceiling_z)
                    if abs(next_z - cur_z) < 1.0:
                        reached_ceiling = True
                        break
                    prev_step_z = cur_z
                    mid_step_hit["z"] = None
                    landed_z, load_v, ok = _guarded_move(next_z, vel=coarse_vel, acc=16, on_tick=_coarse_watch_tick)
                    if not ok:
                        return _make_result(found=False, z_deg=landed_z)
                    smp = _grab_sample(landed_z, load_v, phase="coarse")
                    cur_z = landed_z

                    if mid_step_hit["z"] is not None or _has_structure(smp, _quiet_bg(), allow_bokeh=True):
                        detected_z = mid_step_hit["z"] if mid_step_hit["z"] is not None else landed_z
                        prev_quiet_z = prev_step_z
                        break

                    if smp["score"] < 28.0:
                        quiet_scores.append(smp["score"])
                    if abs(landed_z - hard_ceiling_z) <= 1.5:
                        reached_ceiling = True
                        break
                    if abs(landed_z - prev_step_z) < 1.0:
                        # Clamped cleanly at an existing stage safety ceiling
                        reached_ceiling = True
                        break

            # No optical structure found anywhere up to the hard geometric ceiling -> abort safely!
            if detected_z is None:
                aborted = True
                abort_reason = "hard_ceiling_reached"
                # Return safely away from ceiling back to start_z (zero risk, moves away from lens)
                if abs(cur_z - start_z) > 2.0 and up_dir * (start_z - cur_z) < 0.0:
                    try:
                        cur_z = _move_stage_z(
                            start_z,
                            vel=max(coarse_vel, 55),
                            acc=20,
                            pwm=eff_pwm,
                            load_guard=None,
                            tol=2.0,
                            timeout=8.0,
                        )
                    except Exception:
                        pass
                self._log(
                    "warn",
                    f"Objective Discovery [{obj_name}]: no optical planes found before hard ceiling "
                    f"Z={hard_ceiling_z:+.1f}° (max safe Z={max_verified_safe_z:+.1f}°, returned to Z={cur_z:+.1f}°)",
                )
                return _make_result(found=False, z_deg=cur_z, reached_hard_ceiling=reached_ceiling)

            # ------------------------------------------------------------------
            # PHASE 3: Guarded fine crawl across the discovered optical band
            # ------------------------------------------------------------------
            # Back off safely AWAY from lens before sweeping fine steps unidirectionally toward lens
            dist_prev = up_dir * (detected_z - prev_quiet_z)
            if 10.0 <= dist_prev <= eff_coarse_step * 2.5:
                fine_start_z = prev_quiet_z
            else:
                fine_start_z = detected_z + away_dir * eff_coarse_step

            if abs(cur_z - fine_start_z) > 1.5:
                landed_z, _lv, ok = _guarded_move(fine_start_z, vel=coarse_vel, acc=18)
                if not ok:
                    return _make_result(found=False, z_deg=landed_z)
                cur_z = landed_z

            fine_samples: list[dict] = []
            active_fine_z: list[float] = []
            first_active_fine_z: Optional[float] = None
            quiet_streak = 0
            peak_min_score = max(28.0, _quiet_bg() * 2.2 + 16.0)

            # Sample fine start point
            smp0 = _grab_sample(cur_z, 0.0, phase="fine")
            fine_samples.append(smp0)
            if _has_structure(smp0, _quiet_bg()):
                first_active_fine_z = cur_z
                active_fine_z.append(cur_z)

            fine_steps_max = int(math.ceil((eff_max_fine_span + eff_coarse_step * 2.0) / eff_fine_step)) + 2
            for _ in range(fine_steps_max):
                if abs(cur_z - hard_ceiling_z) <= 1.0 or _is_past_ceiling(cur_z, hard_ceiling_z, eps=0.0):
                    reached_ceiling = True
                    break
                next_z = _clamp_not_past_ceiling(cur_z + up_dir * eff_fine_step, hard_ceiling_z)
                if abs(next_z - cur_z) < 0.8:
                    reached_ceiling = True
                    break
                prev_f_z = cur_z
                landed_z, load_v, ok = _guarded_move(next_z, vel=fine_vel, acc=16, tol=1.2)
                if not ok:
                    return _make_result(found=False, z_deg=landed_z)
                smp = _grab_sample(landed_z, load_v, phase="fine")
                fine_samples.append(smp)
                cur_z = landed_z

                if _has_structure(smp, _quiet_bg()):
                    if first_active_fine_z is None:
                        first_active_fine_z = landed_z
                    active_fine_z.append(landed_z)
                    quiet_streak = 0
                else:
                    if first_active_fine_z is not None:
                        quiet_streak += 1

                # Clean early stop once BOTH channel walls have been passed and we are back in quiet space
                if first_active_fine_z is not None and quiet_streak >= 2 and len(fine_samples) >= 5:
                    live_pks = extract_focus_peaks(
                        [(s["z_deg"], s["score"]) for s in fine_samples],
                        min_sep_deg=eff_min_wall_sep,
                        max_peaks=4,
                    )
                    strong_pks = [p for p in live_pks if p["sharpness"] >= peak_min_score]
                    if len(strong_pks) >= 2:
                        lens_most_pk = _max_toward_lens(*(p["z_deg"] for p in strong_pks))
                        if up_dir * (cur_z - lens_most_pk) >= eff_fine_step * 1.5:
                            break

                # Span cap measured from first active optical detection (or from detected_z if none active yet)
                span_anchor = first_active_fine_z if first_active_fine_z is not None else detected_z
                if up_dir * (cur_z - span_anchor) >= eff_max_fine_span:
                    break
                if first_active_fine_z is None and up_dir * (cur_z - detected_z) >= max(eff_coarse_step * 1.2, 120.0):
                    break
                if abs(landed_z - hard_ceiling_z) <= 1.5 or abs(landed_z - prev_f_z) < 0.8:
                    reached_ceiling = True
                    break

            # ------------------------------------------------------------------
            # PHASE 4: Optional ultra-fine wall peak extraction inside active band
            # ------------------------------------------------------------------
            ultra_fine_samples: list[dict] = []
            if ultra_fine and active_fine_z:
                band_away_z = _min_toward_lens(*active_fine_z)
                band_lens_z = _max_toward_lens(*active_fine_z)
                uf_pad = max(eff_fine_step * 1.25, eff_uf_step * 2.5)
                uf_away_z = band_away_z + away_dir * uf_pad
                uf_lens_z = _min_toward_lens(
                    band_lens_z + up_dir * uf_pad,
                    max_verified_safe_z,
                    hard_ceiling_z,
                )
                uf_span = up_dir * (uf_lens_z - uf_away_z)
                if uf_span >= eff_uf_step * 2.0 and uf_span <= eff_max_fine_span + eff_fine_step * 4.0:
                    # Move safely AWAY to uf_away_z, then step unidirectionally toward lens (zero backlash!)
                    landed_z, load_v, ok = _guarded_move(uf_away_z, vel=fine_vel, acc=18, tol=1.0)
                    if not ok:
                        return _make_result(found=False, z_deg=landed_z)
                    cur_z = landed_z
                    ultra_fine_samples.append(_grab_sample(cur_z, load_v, phase="ultra_fine"))

                    uf_steps_max = int(math.ceil(uf_span / eff_uf_step)) + 2
                    for _ in range(uf_steps_max):
                        if abs(cur_z - uf_lens_z) <= 0.8 or _is_past_ceiling(cur_z, uf_lens_z, eps=0.0):
                            break
                        next_z = _clamp_not_past_ceiling(cur_z + up_dir * eff_uf_step, uf_lens_z)
                        if abs(next_z - cur_z) < 0.5:
                            break
                        prev_u_z = cur_z
                        landed_z, load_v, ok = _guarded_move(next_z, vel=uf_vel, acc=14, tol=0.8)
                        if not ok:
                            return _make_result(found=False, z_deg=landed_z)
                        ultra_fine_samples.append(_grab_sample(landed_z, load_v, phase="ultra_fine"))
                        cur_z = landed_z
                        if abs(landed_z - prev_u_z) < 0.5:
                            break

            # Extract distinct channel wall peaks (preferring ultra-fine when strong)
            analysis_samples = (
                ultra_fine_samples
                if (len(ultra_fine_samples) >= 5 and max(s["score"] for s in ultra_fine_samples) >= peak_min_score)
                else fine_samples
            )
            raw_peaks = extract_focus_peaks(
                [(s["z_deg"], s["score"]) for s in analysis_samples],
                min_sep_deg=eff_min_wall_sep,
                max_peaks=4,
            )
            peaks = [p for p in raw_peaks if p["sharpness"] >= peak_min_score]

            if not peaks:
                aborted = True
                abort_reason = "no_distinct_peaks"
                if abs(cur_z - start_z) > 2.0 and up_dir * (start_z - cur_z) < 0.0:
                    try:
                        cur_z = _move_stage_z(start_z, vel=coarse_vel, acc=18, pwm=eff_pwm, tol=2.0, timeout=8.0)
                    except Exception:
                        pass
                self._log("warn", f"Objective Discovery [{obj_name}]: no distinct focal walls confirmed (returned to Z={cur_z:+.1f}°)")
                return _make_result(found=False, z_deg=cur_z, reached_hard_ceiling=reached_ceiling)

            # Enrich each peak with nearest optical telemetry
            for pk in peaks:
                nearest = min(analysis_samples, key=lambda s: abs(s["z_deg"] - pk["z_deg"]))
                pk["dog_p995"] = nearest["dog_p995"]
                pk["dog_norm_e"] = nearest["dog_norm_e"]
                pk["specimen_score"] = nearest["specimen_score"]
                pk["mean_luma"] = nearest["mean_luma"]

            # Order discovered walls strictly from away-from-lens -> closest-to-lens
            walls_ordered = sorted((float(p["z_deg"]) for p in peaks), key=lambda zv: up_dir * zv)
            wall_away_z = walls_ordered[0]
            wall_lens_z = walls_ordered[-1]
            best_peak = peaks[0]  # extract_focus_peaks returns sharpest bio wall first
            best_z = float(best_peak["z_deg"])
            best_s = float(best_peak["sharpness"])

            # ------------------------------------------------------------------
            # PHASE 5: Conservative per-objective limits, parfocal memory & XY seed
            # ------------------------------------------------------------------
            pad_away = float(dprof["wall_pad_away_deg"])
            pad_lens = float(dprof["wall_pad_lens_deg"])
            desired_lens_bound = wall_lens_z + up_dir * pad_lens
            # HARD INVARIANT: NEVER set lens-side limit closer to lens than verified contact-free Z or hard_ceiling_z!
            safe_lens_bound = _min_toward_lens(desired_lens_bound, max_verified_safe_z, hard_ceiling_z)
            safe_away_bound = wall_away_z + away_dir * pad_away

            if up_dir >= 0:
                new_z_min = round(safe_away_bound, 2)
                new_z_max = round(safe_lens_bound, 2)
            else:
                new_z_min = round(safe_lens_bound, 2)
                new_z_max = round(safe_away_bound, 2)
            new_z_ceil = round(safe_lens_bound, 3)

            band_pad = 15.0 if obj_name in ("40x", "100x") else (120.0 if obj_name == "4x" else 36.0)
            band_lo = max(new_z_min, min(wall_away_z, wall_lens_z) - band_pad)
            band_hi = min(new_z_max, max(wall_away_z, wall_lens_z) + band_pad)
            focus_band = [round(band_lo, 1), round(band_hi, 1)] if band_hi > band_lo + 2.0 else None

            applied_limits_dict: Optional[dict] = None
            limits_applied = False
            xy_seeded = False
            xy_seed_source: Optional[str] = None

            if apply_limits:
                if hasattr(self.stage, "set_objective_z_limits"):
                    self.stage.set_objective_z_limits(
                        z_min_deg=new_z_min,
                        z_max_deg=new_z_max,
                        z_ceiling_deg=new_z_ceil,
                        parfocal_z_deg=round(best_z, 3),
                        focus_band_deg=focus_band,
                    )
                else:
                    self.stage.update_calibration(z_ceiling_deg=new_z_ceil)
                limits_applied = True
                applied_limits_dict = {
                    "z_min_deg": new_z_min,
                    "z_max_deg": new_z_max,
                    "z_ceiling_deg": new_z_ceil,
                    "parfocal_z_deg": round(best_z, 3),
                    "focus_band_deg": focus_band,
                }

                # Optional initial deg_per_px_matrix scaled from calibrated reference objective
                if seed_xy_matrix:
                    target_entry = objectives_map.get(obj_name) or {}
                    target_already_cal = bool(target_entry.get("calibrated"))
                    if (not target_already_cal) or force_seed_xy_matrix:
                        seed_ref = ref_objective if ref_objective != obj_name else "10x"
                        ref_entry = objectives_map.get(seed_ref) or {}
                        ref_mat = ref_entry.get("deg_per_px_matrix")
                        ref_mag = float(DISCOVERY_OBJECTIVE_PROFILES.get(seed_ref, {}).get("mag", 10.0))
                        tgt_mag = float(dprof["mag"])
                        if (
                            seed_ref != obj_name
                            and bool(ref_entry.get("calibrated"))
                            and isinstance(ref_mat, list)
                            and len(ref_mat) == 2
                            and len(ref_mat[0]) == 2
                            and len(ref_mat[1]) == 2
                            and tgt_mag > 0.0
                        ):
                            scale = ref_mag / tgt_mag
                            seeded_mat = [
                                [round(float(ref_mat[r][c]) * scale, 6) for c in range(2)]
                                for r in range(2)
                            ]
                            # Keep calibrated=False so operator knows this is an analytical initial seed
                            self.stage.update_calibration(deg_per_px_matrix=seeded_mat)
                            xy_seeded = True
                            xy_seed_source = seed_ref

            # Park cleanly in crisp focus on the sharpest bio wall (guarded unidirectional approach!)
            if abs(cur_z - best_z) > 1.0:
                bl = min(self._z_backlash_deg, 6.0)
                if up_dir * (best_z - cur_z) < 0.0 and bl > 0.5:
                    pre_z = best_z + away_dir * bl
                    _lz, _lv, ok_pre = _guarded_move(pre_z, vel=fine_vel, acc=16, tol=1.0)
                    if not ok_pre:
                        return _make_result(found=False, z_deg=_lz)
                landed_best, _lv_b, ok_best = _guarded_move(best_z, vel=uf_vel, acc=14, tol=0.8)
                if not ok_best:
                    return _make_result(found=False, z_deg=landed_best)
                cur_z = landed_best

            with self._lock:
                self._focus_peaks = peaks
                self._focus_peak_idx = 0
                self._z_profile = self._downsample_z_profile([(s["z_deg"], s["score"]) for s in analysis_samples])
                self._last_focus_time_s = round(time.monotonic() - t0, 2)
                self._hold_focus_sharpness = best_s
                self._tilt_samples.clear()
                self._tilt_slope = (0.0, 0.0)

            wall_str = ", ".join(f"{z:+.1f}°" for z in walls_ordered)
            self._log(
                "ok",
                f"Objective Discovery [{obj_name}] ({time.monotonic() - t0:.1f}s): {len(walls_ordered)} wall(s) "
                f"[{wall_str}] → parfocal Z={best_z:+.1f}°, limits [{new_z_min:+.1f}°, {new_z_max:+.1f}°], "
                f"ceil={new_z_ceil:+.1f}° (max load {max_observed_load:.1f}%)",
            )
            return _make_result(
                found=True,
                z_deg=best_z,
                sharpness=best_s,
                peaks=peaks,
                walls_z=walls_ordered,
                reached_hard_ceiling=reached_ceiling,
                limits_applied=limits_applied,
                applied_limits=applied_limits_dict,
                xy_seeded=xy_seeded,
                xy_seed_source=xy_seed_source,
            )
        finally:
            with self._lock:
                self._focus_busy = False
            if was_hold and not aborted:
                self.set_hold_focus(True)
            self._notify()

    def jump_to_z_plane(self, target_z: float, polish: bool = False) -> dict:
        """Glide Z cleanly to a user-selected depth on the Z-Column visualizer (unidirectional +Z approach)."""
        if not self.stage.get_status()["connected"]:
            raise RuntimeError("Connect the U2D2 stage controller before jumping Z planes.")
        with self._lock:
            if self._focus_busy:
                raise RuntimeError("Autofocus sweep already in progress.")
            self._focus_busy = True
            was_hold = self._hold_focus_enabled
        if was_hold:
            self.set_hold_focus(False)
        t0 = time.monotonic()
        try:
            lo, hi, obj_name = self._resolve_z_sweep_bounds()
            tz = max(lo, min(hi, float(target_z)))
            safe_z_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))
            if polish and self.camera.get_status()["streaming"]:
                final_z, final_s = self._fine_polish_z(tz, obj_name, lo, hi)
            else:
                cur_z, _m, _tr = self.stage.read_axis_live("Z")
                pre_drop = (self._z_backlash_deg + 3.0) if self._z_backlash_deg > 0.0 else 0.0
                if pre_drop > 0.0 and cur_z > (tz - pre_drop + 1.0):
                    pre_t = max(lo, tz - pre_drop)
                    hop_to = max(5.0, abs(pre_t - cur_z) / 22.0 + 3.5)
                    self.stage.move_axis_and_wait(
                        "Z", pre_t, profile_velocity=52, profile_acceleration=18, goal_pwm=safe_z_pwm, timeout_s=hop_to, tol_deg=1.2
                    )
                cur2, _m2, _tr2 = self.stage.read_axis_live("Z")
                hop_to2 = max(5.0, abs(tz - cur2) / 20.0 + 3.5)
                final_z = self.stage.move_axis_and_wait(
                    "Z", tz, profile_velocity=42 if abs(tz - cur2) > 20.0 else 28, profile_acceleration=14, goal_pwm=safe_z_pwm, timeout_s=hop_to2, tol_deg=0.8
                )
                final_s = self._sample_sharpness_now() if self.camera.get_status()["streaming"] else 0.0
            elapsed = round(time.monotonic() - t0, 2)
            with self._lock:
                self._hold_focus_sharpness = final_s
                self._patrol_anchor_z = float(final_z)
                self._camp_last_z_step_mono = time.monotonic()
                for idx, pk in enumerate(self._focus_peaks):
                    if abs(float(pk.get("z_deg", 0.0)) - final_z) <= 12.0:
                        self._focus_peak_idx = idx
                        break
            self._log("ok", f"Z-Plane Jump ({elapsed:.1f}s) -> Z={final_z:+.1f}° (Sharp {final_s:.0f})")
            return {
                "z_deg": round(float(final_z), 2),
                "sharpness": round(float(final_s), 1),
                "elapsed_s": elapsed,
                "vision": self.get_status(),
            }
        finally:
            with self._lock:
                self._focus_busy = False
            if was_hold:
                self.set_hold_focus(True)

    def dive_to_track(self, track_id: Optional[int] = None) -> dict:
        """Pull Z directly onto an out-of-focus organism (e.g. a big fast swimmer passing below the current plane!).

        If `track_id` is omitted, automatically targets the largest/fastest blurry mover currently visible.
        """
        if not self.camera.get_status()["streaming"]:
            raise RuntimeError("Start the Server (OpenCV) camera feed before diving to a target.")
        if not self.stage.get_status()["connected"]:
            raise RuntimeError("Connect the U2D2 stage controller before diving to a target.")
        with self._lock:
            if self._focus_busy:
                raise RuntimeError("Autofocus sweep already in progress.")
            target_tr = None
            if track_id is not None:
                target_tr = next((t for t in self._tracks if t.track_id == int(track_id)), None)
            if target_tr is None and self._tracks:
                # Prefer the largest/fastest out-of-focus organism first, then strongest live track!
                oof = [t for t in self._tracks if t.misses <= 2 and t.focus_score < 280.0]
                pool = oof if oof else [t for t in self._tracks if t.misses <= 2]
                if pool:
                    target_tr = max(pool, key=lambda t: (t.area_px ** 0.5) * max(1.0, t.speed_px_s))
            if target_tr is None:
                raise RuntimeError("No active moving organism visible to dive onto.")
            tid = target_tr.track_id
            bbox = tuple(int(v) for v in target_tr.bbox)
            self._locked_id = tid
            self._dive_track_id = tid
            self._focus_busy = True
            was_hold = self._hold_focus_enabled
        if was_hold:
            self.set_hold_focus(False)

        t0 = time.monotonic()
        start_stop_gen = getattr(self.stage, "stop_generation", 0)
        try:
            lo, hi, obj_name = self._resolve_z_sweep_bounds()
            prof = get_objective_vision_profile(obj_name)
            cur_z, _m, _tr = self.stage.read_axis_live("Z")
            cal = self.stage.get_calibration()
            band = cal["objectives"][obj_name].get("focus_band_deg")
            # Default dive preference: if currently in the upper half of the bio band, probe DOWN (-Z) first!
            prefer_dir = -1
            if isinstance(band, list) and len(band) == 2 and cur_z < 0.5 * (band[0] + band[1]):
                prefer_dir = 1
            dive_step = float(prof["med_step_deg"])
            dive_radius = 120.0 if obj_name == "10x" else (280.0 if obj_name == "4x" else 35.0)
            b_lo = max(lo, cur_z - dive_radius)
            b_hi = min(hi, cur_z + dive_radius)
            z_bl = self._z_backlash_deg if obj_name not in ("40x", "100x") else min(self._z_backlash_deg, 6.0)

            z0, s0, last_seq = self._measure_settled_sharpness(cur_z, bbox, vel=32)
            chosen_dir = 0
            best_z, best_s = z0, s0
            for try_dir in (prefer_dir, -prefer_dir):
                if getattr(self.stage, "stop_generation", 0) != start_stop_gen:
                    raise RuntimeError("Dive cancelled by Stop.")
                step_eff = dive_step if try_dir > 0 else (dive_step + z_bl)
                cand_z = max(b_lo, min(b_hi, z0 + try_dir * step_eff))
                if abs(cand_z - z0) < 1.0:
                    continue
                az, sc, last_seq = self._measure_settled_sharpness(cand_z, bbox, vel=32, last_seq=last_seq)
                if sc > max(s0 * 1.08, s0 + 12.0):
                    chosen_dir = try_dir
                    best_z, best_s = az, sc
                    break

            if chosen_dir != 0:
                ramp_z, _rs, last_seq = self._ramp_to_peak_z(
                    best_z, best_s, chosen_dir, dive_radius, b_lo, b_hi, bbox,
                    climb_vel=min(int(prof["ramp_vel"]) + 8, 36), last_seq=last_seq,
                )
                best_z, best_s = self._fine_polish_z(ramp_z, obj_name, b_lo, b_hi, bbox=bbox)
            else:
                # Sweep downward first (under current plane!) then upward to locate the swimmer's depth
                samples = self._run_z_sweep_pass(
                    b_lo, b_hi, cur_z, b_lo, b_hi, obj_name, min(40, int(prof["band_vel"])),
                    use_user_roi=True, fixed_roi_bbox=bbox, early_stop_peak=False,
                )
                if samples:
                    raw_z, _ = max(samples, key=lambda p: p[1])
                    best_z, best_s = self._fine_polish_z(raw_z, obj_name, b_lo, b_hi, bbox=bbox)

            elapsed = round(time.monotonic() - t0, 2)
            if best_s >= 80.0:
                self.stage.record_focus_sample(best_z, reset=False)
            with self._lock:
                self._hold_focus_sharpness = best_s
            self._log("ok", f"Z-Dive onto #{tid} ({elapsed:.1f}s): Z={cur_z:+.1f}° → {best_z:+.1f}° (Sharp {best_s:.0f})")
            return {
                "track_id": tid,
                "start_z_deg": round(float(cur_z), 2),
                "z_deg": round(float(best_z), 2),
                "sharpness": round(float(best_s), 1),
                "elapsed_s": elapsed,
                "vision": self.get_status(),
            }
        finally:
            with self._lock:
                self._dive_track_id = None
                self._focus_busy = False
            if was_hold:
                self.set_hold_focus(True)

    def pan_by_screen_delta(
        self,
        dx_norm: float,
        dy_norm: float,
        backlash_comp: bool = True,
        stream: bool = False,
    ) -> dict:
        """Grab-to-Pan XY slewing ("one big image" drag): convert a normalized viewport drag
        `(dx_norm, dy_norm)` into calibrated, backlash-compensated, soft-limit-clamped XY motor degrees.

        Dragging the feed RIGHT (`dx_norm > 0`) pulls the specimen right on screen — identical to
        panning Google Maps or dragging a single giant image!
        """
        st = self.stage.get_status()
        if not st.get("connected"):
            raise RuntimeError("Stage is not connected.")
        cal = st.get("calibration") or {}
        obj_name = cal.get("active_objective", "10x")
        obj_cfg = (cal.get("objectives") or {}).get(obj_name, {})
        mat_base = np.array(obj_cfg.get("deg_per_px_matrix", [[0.005, 0.0], [0.0, 0.005]]), dtype=np.float64)

        with self._lock:
            fw = max(320, int(self._last_frame_w or 1280))
            fh = max(180, int(self._last_frame_h or 720))
            _vx0, _vy0, vw, vh = self._last_view_rect
            if vw <= 0 or vh <= 0 or vw > fw or vh > fh:
                vw, vh = fw, fh
            # Release any active target lock cleanly when the human grabs & pans the slide
            self._locked_id = None
            self._user_locked_id = None

        # Convert viewport fraction -> native camera pixels (auto-accounting for digital zoom!),
        # then scale into mat_base's 1280px canonical coordinate space.
        res_scale = max(0.25, float(fw) / 1280.0)
        cam_dx_1280 = (float(np.clip(dx_norm, -1.5, 1.5)) * float(vw)) / res_scale
        cam_dy_1280 = (float(np.clip(dy_norm, -1.5, 1.5)) * float(vh)) / res_scale
        # Negative sign: dragging the specimen right (+dx) moves the camera window left (-dx) in slide coordinates!
        slide_delta = mat_base @ np.array([-cam_dx_1280, -cam_dy_1280], dtype=np.float64)
        max_step = 4.5 if obj_name in ("40x", "100x") else (28.0 if obj_name == "4x" else 14.0)
        d_sx = float(np.clip(slide_delta[0], -max_step, max_step))
        d_sy = float(np.clip(slide_delta[1], -max_step, max_step))

        ax_map = {a["name"]: a for a in st.get("axes", [])}
        pos_now = self.stage.get_positions_snapshot()
        mx_now = float(pos_now.get("X") if pos_now.get("X") is not None else 0.0)
        my_now = float(pos_now.get("Y") if pos_now.get("Y") is not None else 0.0)

        with self._lock:
            if backlash_comp:
                dx_m = self._slide_delta_to_motor_delta("X", d_sx, mx_now, reverse_thresh=0.05) if abs(d_sx) >= 0.04 else 0.0
                dy_m = self._slide_delta_to_motor_delta("Y", d_sy, my_now, reverse_thresh=0.05) if abs(d_sy) >= 0.04 else 0.0
            else:
                dx_m, dy_m = d_sx, d_sy

        def _clamp_target(ax_name: str, cur_v: float, delta_v: float) -> float:
            ax_d = ax_map.get(ax_name, {})
            lo = ax_d.get("effective_min_deg") if ax_d.get("effective_min_deg") is not None else ax_d.get("min_deg")
            hi = ax_d.get("effective_max_deg") if ax_d.get("effective_max_deg") is not None else ax_d.get("max_deg")
            tgt = cur_v + delta_v
            if lo is not None:
                tgt = max(float(lo), tgt)
            if hi is not None:
                tgt = min(float(hi), tgt)
            return tgt

        tx = _clamp_target("X", mx_now, dx_m)
        ty = _clamp_target("Y", my_now, dy_m)
        eff_dx = tx - mx_now
        eff_dy = ty - my_now

        if abs(eff_dx) >= 0.04 or abs(eff_dy) >= 0.04:
            if stream and hasattr(self.stage, "stream_delta_deg"):
                self.stage.stream_delta_deg(eff_dx, eff_dy, 0.0, allow_z_channel_clamp=True)
            else:
                if abs(eff_dx) >= 0.04:
                    self.stage.move_abs("X", tx)
                if abs(eff_dy) >= 0.04:
                    self.stage.move_abs("Y", ty)
            with self._lock:
                self._parked_bg_small = None
                self._parked_bg_frames = 0
                self._last_xy_moving_mono = time.monotonic()

        return {
            "moved": bool(abs(eff_dx) >= 0.04 or abs(eff_dy) >= 0.04),
            "dx_deg": round(eff_dx, 3),
            "dy_deg": round(eff_dy, 3),
            "target_x": round(tx, 2),
            "target_y": round(ty, 2),
            "slide_delta_deg": [round(d_sx, 3), round(d_sy, 3)],
        }

    def click_focus_detection(
        self,
        norm_x: float,
        norm_y: float,
        auto_focus: bool = True,
        track_xy: bool = True,
    ) -> dict:
        """Click directly on a detected microbe box on the video feed to select it, pull Z focus
        onto its depth plane, and optionally engage live XYZ tracking (`track_live`) to follow it!

        If no active detection box is near the click point, focuses on a local 160x160 ROI centered
        at the click spot so clicking any untracked blurry swimmer still works seamlessly.
        """
        _seq, _ts, bgr = self.camera.get_latest_bgr()
        if bgr is None:
            raise RuntimeError("No live camera frame available.")
        fh, fw = bgr.shape[:2]
        with self._lock:
            vx0, vy0, vw, vh = self._last_view_rect
            tracks_snap = list(self._tracks)
            locked_now = self._locked_id
        if vw <= 0 or vh <= 0 or (vx0 + vw) > fw or (vy0 + vh) > fh:
            vx0, vy0, vw, vh = 0, 0, fw, fh

        px = float(vx0 + max(0.0, min(1.0, float(norm_x))) * vw)
        py = float(vy0 + max(0.0, min(1.0, float(norm_y))) * vh)
        pad = max(24.0, 36.0 * (fw / 1280.0))

        # Hit-test visible tracks (generous click pad; smallest enclosing box wins if overlapping!)
        hits: list[tuple[float, float, TrackedMicrobe]] = []
        for tr in tracks_snap:
            if tr.track_id != locked_now and tr.confidence < 0.36 and tr.misses > 2:
                continue
            bx, by, bw, bh = tr.bbox
            if (bx - pad) <= px <= (bx + bw + pad) and (by - pad) <= py <= (by + bh + pad):
                dist = math.hypot(px - tr.cx, py - tr.cy)
                hits.append((float(bw * bh), dist, tr))
        hits.sort(key=lambda item: (item[0], item[1]))

        if hits:
            chosen = hits[0][2]
            tid = chosen.track_id
            now_click = time.monotonic()
            cal_c = self.stage.get_calibration()
            obj_c = cal_c["active_objective"]
            res_sc_c = max(0.25, float(fw) / 1280.0)
            um_px_c = float(cal_c["objectives"][obj_c].get("um_per_px", 0.65)) / res_sc_c
            # Clear any pinned User ROI & freeze organism appearance template/area so giant boulders can NEVER hijack!
            chosen.pin_lock_appearance()
            with self._lock:
                self._user_roi = None
                self._locked_id = tid
                self._user_locked_id = tid
                self._user_locked_mono = now_click
                self._user_locked_init_spd_um = float(chosen.speed_px_s * um_px_c)
                self._sluggish_since_mono = 0.0
                self._chase_started_mono = now_click
                self._exit_reacquire_hint = None
                self._committed_slide_target = {"X": None, "Y": None}
            self.z_chaser.reset()

            # Non-blocking 1-click high-speed XYZ pursuit:
            # Engage boosted track_live and clear settle clocks so _vision_loop launches a synchronized,
            # critically-damped coupled 2-axis Smith-Predictor pull-in on the very next camera frame (<35 ms)!
            # (Avoids unsynchronized HTTP-thread giant slews that caused 310px 1-frame blur jumps!)
            stage_connected = bool(self.stage.get_status().get("connected"))
            if track_xy and stage_connected:
                with self._lock:
                    self._last_servo_mono = 0.0
                    self._axis_settle_mono = {"X": 0.0, "Y": 0.0}
                    self._committed_slide_target = {"X": None, "Y": None}
                self.set_mode("track_live", z_chase_enabled=bool(auto_focus))

                self._log(
                    "ok",
                    f"Clicked #{tid} ({chosen.taxon_label or 'Microbe'}) -> Instant High-Speed XYZ Pursuit",
                )
                return {
                    "hit": "track",
                    "track_id": tid,
                    "tracking_xy": True,
                    "dive_result": None,
                    "vision": self.get_status(),
                }

            self._log(
                "ok",
                f"Clicked detection #{tid} ({chosen.taxon_label or 'Microbe'}) -> {'Lock + Z-Dive' if auto_focus else 'Locked'}",
            )
            dive_res = None
            if auto_focus and stage_connected:
                try:
                    dive_res = self.dive_to_track(tid)
                except Exception as exc:
                    self._log("warn", f"Click Z-dive on #{tid} skipped: {exc}")
            return {
                "hit": "track",
                "track_id": tid,
                "tracking_xy": False,
                "dive_result": dive_res,
                "vision": self.get_status(),
            }

        # No tracked box under cursor -> focus a local spot right where the user clicked!
        if not auto_focus:
            return {"hit": "none", "track_id": None, "tracking_xy": False, "vision": self.get_status()}
        box_sz = max(96, int(round(140 * (fw / 1280.0))))
        rx = max(0, min(fw - box_sz, int(round(px - box_sz * 0.5))))
        ry = max(0, min(fh - box_sz, int(round(py - box_sz * 0.5))))
        self._log("info", f"Clicked untracked spot ({int(px)},{int(py)}) -> focusing local {box_sz}px ROI")
        roi_res = self.set_user_roi(rx, ry, box_sz, box_sz, label="", auto_focus=True)
        return {
            "hit": "spot",
            "track_id": None,
            "tracking_xy": False,
            "focus_result": roi_res.get("focus_result"),
            "vision": self.get_status(),
        }

    def next_focus_plane(self) -> dict:
        """Hop to the next discovered focal plane (e.g. off top/bottom glass onto specimen plane)."""
        with self._lock:
            peaks = list(self._focus_peaks)
            cur_idx = self._focus_peak_idx
            busy = self._focus_busy
        if busy:
            raise RuntimeError("Autofocus sweep already in progress.")
        if not peaks:
            # First time: run Quick Focus, then jump to plane #2 if multiple planes exist
            res = self.quick_focus()
            if res["total_planes"] > 1:
                return self.next_focus_plane()
            return res

        t0 = time.monotonic()
        with self._lock:
            self._focus_busy = True
            was_hold = self._hold_focus_enabled
        if was_hold:
            self.set_hold_focus(False)

        try:
            lo, hi, obj_name = self._resolve_z_sweep_bounds()
            next_idx = (cur_idx + 1) % len(peaks)
            target_z = peaks[next_idx]["z_deg"]
            best_z, best_s = self._fine_polish_z(target_z, obj_name, lo, hi)
            peaks[next_idx]["z_deg"] = round(best_z, 2)
            peaks[next_idx]["sharpness"] = round(best_s, 1)
            elapsed = round(time.monotonic() - t0, 2)

            if best_s >= 30.0:
                self.stage.record_focus_sample(best_z, reset=False)

            with self._lock:
                self._focus_peaks = peaks
                self._focus_peak_idx = next_idx
                self._last_focus_time_s = elapsed
                self._hold_focus_sharpness = best_s
                self._tilt_samples.clear()
                self._tilt_slope = (0.0, 0.0)

            self._log(
                "ok",
                f"Next Focus ({elapsed:.1f}s) → Plane {next_idx + 1}/{len(peaks)} Z={best_z:+.1f}° (Sharp {best_s:.0f})",
            )
            return {
                "elapsed_s": elapsed,
                "active_plane": next_idx + 1,
                "total_planes": len(peaks),
                "z_deg": round(best_z, 2),
                "sharpness": round(best_s, 1),
                "peaks": peaks,
                "vision": self.get_status(),
            }
        finally:
            with self._lock:
                self._focus_busy = False
            if was_hold:
                self.set_hold_focus(True)

    def set_hold_focus(self, enabled: bool) -> dict:
        """Toggle continuous closed-loop Z Hold Focus (live sharpness feedback + online tilt feed-forward)."""
        with self._lock:
            self._hold_focus_enabled = bool(enabled)
            if not enabled:
                self._hold_focus_state = "OFF"
                self._hold_focus_stop.set()
                worker = self._hold_focus_thread
                self._hold_focus_thread = None
                if worker is not None and worker is not threading.current_thread():
                    self._lock.release()
                    try:
                        worker.join(timeout=1.5)
                    finally:
                        self._lock.acquire()
                self._log("info", "Hold Focus OFF")
                return self.get_status()

            self._hold_focus_state = "LOCKED"
            self._hold_focus_stop.clear()
            if self._hold_focus_thread is None or not self._hold_focus_thread.is_alive():
                t = threading.Thread(target=self._hold_focus_loop, name="autoscope-hold-focus", daemon=True)
                self._hold_focus_thread = t
                t.start()
            self._log("ok", "Hold Focus ON — live closed-loop sharpness feedback + tilt compensation")
        return self.get_status()

    def _record_tilt_lock_locked(self, x_deg: float, y_deg: float, z_deg: float) -> None:
        """Record a sharp focus lock (X, Y, Z) and refit local slide tilt (dZ/dX, dZ/dY) online."""
        # Replace nearby sample so stationary dwelling doesn't swamp spread-out XY points
        for i, (sx, sy, _sz) in enumerate(self._tilt_samples):
            if math.hypot(x_deg - sx, y_deg - sy) < 3.0:
                self._tilt_samples[i] = (x_deg, y_deg, z_deg)
                break
        else:
            self._tilt_samples.append((x_deg, y_deg, z_deg))

        if len(self._tilt_samples) < 3:
            return
        pts = np.array(self._tilt_samples, dtype=np.float64)
        X_mat = pts[:, :2] - np.mean(pts[:, :2], axis=0)
        z_vec = pts[:, 2] - np.mean(pts[:, 2])
        # Ridge-regularized least squares so single-axis panning (only X mounted) solves dZ/dX cleanly while dZ/dY stays 0!
        reg = np.diag([25.0, 25.0])
        try:
            slope = np.linalg.solve(X_mat.T @ X_mat + reg, X_mat.T @ z_vec)
            # Clamp to realistic slide tilt (<= 12 deg Z per 1 deg XY)
            dz_dx = float(np.clip(slope[0], -12.0, 12.0))
            dz_dy = float(np.clip(slope[1], -12.0, 12.0))
            self._tilt_slope = (round(dz_dx, 3), round(dz_dy, 3))
        except Exception:
            pass

    def _hold_focus_loop(self) -> None:
        """Critically-damped, zero-oscillation Hold Focus using latency-compensated ramps + settled peak fit.

        Eliminates limit-cycle hunting:
          1. Gentle perturbation probe (±3.5° normal / ±6.0° soft) with 2-frame UVC settle flush & noise-immune
             gain gate (+8% and +12 pts) so CMOS shot noise NEVER fires false climbs.
          2. Latency-compensated live-encoder ramp (`_ramp_to_peak_z`, vel=24, pacc=8) followed by a tight
             3-point parabolic micro-polish so narrow 12° peaks (e.g. translucent amoebae) lock within ±1°.
          3. Sets `ref_sharp = final_s` (actual settled sharpness, never poisoned by mid-motion peak).
          4. Exponential converged backoff (3.5s -> 7s -> 14s) whenever neither direction improves focus,
             immediately waking on XY motion, new target, or genuine >=22% sharpness drop.
        """
        ref_sharp = 0.0
        sharp_ema = 0.0
        last_cmd_mono = 0.0
        last_seq = -1
        last_pos = self.stage.get_positions_snapshot()
        stable_frames = 0
        low_sharp_streak = 0
        last_climb_dir = 0
        last_subj_id: Optional[int] = None
        converged_backoff_s = 0.0

        _s0, _t0, bgr0 = self.camera.get_latest_bgr()
        if bgr0 is not None and last_pos.get("Z") is not None:
            init_s = self._score_frame_or_subject(bgr0, self._active_subject_bbox())
            if init_s >= 35.0:
                ref_sharp = init_s
                sharp_ema = init_s

        def _clamp_to_band(target_z: float, band: Optional[list[float]], margin: float) -> float:
            if isinstance(band, list) and len(band) == 2:
                return max(float(band[0]) - margin, min(float(band[1]) + margin, target_z))
            return target_z

        while not self._hold_focus_stop.is_set():
            if not self.camera.get_status()["streaming"] or not self.stage.get_status()["connected"]:
                self._hold_focus_stop.wait(0.25)
                continue
            with self._lock:
                if self._focus_busy or self._calibrating or self._mode in ("track_live", "autonomous"):
                    self._hold_focus_stop.wait(0.20)
                    continue
                dz_dx, dz_dy = self._tilt_slope

            seq, _ts, bgr = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.14)
            if bgr is None:
                continue
            last_seq = seq
            subj_id, subj_bbox = self._active_subject_info()
            new_blurry_swimmer = False
            raw_sharp = self._score_frame_or_subject(bgr, subj_bbox)
            blurry_target = subj_bbox is not None and raw_sharp < 165.0
            if subj_id is not None and subj_id != last_subj_id:
                last_subj_id = subj_id
                converged_backoff_s = 0.0  # New subject -> allow immediate check!
                if blurry_target:
                    new_blurry_swimmer = True
                    sharp_ema = raw_sharp
            elif subj_id is None:
                last_subj_id = None
            if not new_blurry_swimmer:
                sharp_ema = raw_sharp if sharp_ema <= 0.0 else (0.72 * sharp_ema + 0.28 * raw_sharp)

            now = time.monotonic()
            pos_now = self.stage.get_positions_snapshot()
            dx_xy = (pos_now.get("X") or 0.0) - (last_pos.get("X") or 0.0)
            dy_xy = (pos_now.get("Y") or 0.0) - (last_pos.get("Y") or 0.0)
            xy_moved = abs(dx_xy) > 0.35 or abs(dy_xy) > 0.35
            last_pos = pos_now
            if xy_moved:
                converged_backoff_s = 0.0

            cal = self.stage.get_calibration()
            obj_name = cal["active_objective"]
            prof = get_objective_vision_profile(obj_name)
            is_high_mag = obj_name in ("40x", "100x")
            is_soft = subj_bbox is not None and sharp_ema < 165.0
            probe_step = float(prof["probe_soft_deg"]) if (is_soft and converged_backoff_s == 0.0) else float(prof["probe_fine_deg"])
            max_excursion = float(prof["hold_excursion_deg"]) if is_soft else float(prof["hold_excursion_deg"]) * 0.6
            climb_vel = int(prof["ramp_vel"])
            band = cal["objectives"][obj_name].get("focus_band_deg")
            band_margin = float(prof["band_margin_deg"])
            lo_lim, hi_lim, _ = self._resolve_z_sweep_bounds()
            eff_lo = max(lo_lim, float(band[0]) - band_margin) if (isinstance(band, list) and len(band) == 2) else lo_lim
            eff_hi = min(hi_lim, float(band[1]) + band_margin) if (isinstance(band, list) and len(band) == 2) else hi_lim
            z_cur = pos_now.get("Z")

            # 1) Smooth tilt feed-forward while panning X/Y
            if xy_moved and z_cur is not None and (abs(dz_dx) > 0.02 or abs(dz_dy) > 0.02):
                ff_z = float(np.clip(dz_dx * dx_xy + dz_dy * dy_xy, -18.0, 18.0))
                clamped_target = _clamp_to_band(float(z_cur) + ff_z, band, band_margin)
                delta_apply = clamped_target - float(z_cur)
                if abs(delta_apply) >= 0.4:
                    self.stage.stream_delta_deg(0.0, 0.0, delta_apply, allow_z_channel_clamp=False)
                    with self._lock:
                        self._hold_focus_sharpness = sharp_ema
                        self._hold_focus_state = "TILT"
                    last_cmd_mono = now
                    continue

            # Blank water check
            dog_has_blurry = False
            if sharp_ema < 12.0:
                g_sm = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
                dog_r = np.abs(cv2.GaussianBlur(g_sm, (5, 5), 0) - cv2.GaussianBlur(g_sm, (31, 31), 0))
                dog_has_blurry = float(np.percentile(dog_r[18:162, 32:288], 99.6)) >= 4.5
            if sharp_ema < 12.0 and not dog_has_blurry:
                ref_sharp = max(ref_sharp * 0.94, sharp_ema)
                with self._lock:
                    self._hold_focus_sharpness = sharp_ema
                    self._hold_focus_state = "IDLE"
                self._hold_focus_stop.wait(0.08)
                continue

            if ref_sharp <= 0.0:
                ref_sharp = sharp_ema
            else:
                decay = 0.94 if xy_moved else 0.996
                ref_sharp = max(ref_sharp * decay, sharp_ema)

            # 2) Critically-damped trigger with converged backoff (stops oscillation dead on low-contrast peaks!)
            drop_ratio = 0.78 if subj_bbox is not None else 0.82
            real_drop = (sharp_ema < ref_sharp * drop_ratio) and ((ref_sharp - sharp_ema) >= 14.0)
            if real_drop:
                converged_backoff_s = 0.0  # Real defocus occurred -> wake immediately!
            soft_retry_wait = max(3.5, converged_backoff_s)
            still_blurry_retry = is_soft and ((now - last_cmd_mono) >= soft_retry_wait) and (converged_backoff_s < 14.0)

            cooldown = 0.0 if new_blurry_swimmer else max(
                converged_backoff_s if not real_drop else 0.0,
                0.9 if (subj_bbox is not None and last_climb_dir != 0) else 1.5,
            )
            min_streak = 1 if (new_blurry_swimmer or still_blurry_retry) else (3 if subj_bbox is not None else 4)
            if new_blurry_swimmer or still_blurry_retry or real_drop or (dog_has_blurry and sharp_ema < 18.0):
                low_sharp_streak += 1
            else:
                low_sharp_streak = 0

            need_repeak = (
                z_cur is not None
                and not xy_moved
                and (now - last_cmd_mono) >= cooldown
                and low_sharp_streak >= min_streak
            )
            if need_repeak:
                low_sharp_streak = 0
                z_anchor, s_anchor, last_seq = self._measure_settled_sharpness(float(z_cur), subj_bbox, vel=24, last_seq=last_seq)
                best_z, best_s = z_anchor, s_anchor
                first_dir = self._predict_z_direction(bgr, bbox=subj_bbox)
                if first_dir not in (-1, 1):
                    first_dir = last_climb_dir if last_climb_dir in (-1, 1) else 1

                with self._lock:
                    self._hold_focus_state = "PROBE"

                chosen_dir = 0
                z_bl = self._z_backlash_deg if not is_high_mag else min(self._z_backlash_deg, 8.0)
                for try_dir in (first_dir, -first_dir):
                    if self._hold_focus_stop.is_set():
                        break
                    # When reversing into -Z from a +Z-loaded lock, include Z backlash take-up so optics actually move!
                    step_eff = probe_step if try_dir > 0 else (probe_step + z_bl)
                    cand_z = max(eff_lo, min(eff_hi, z_anchor + try_dir * step_eff))
                    if abs(cand_z - z_anchor) < 0.6:
                        continue
                    az, sc, last_seq = self._measure_settled_sharpness(cand_z, subj_bbox, vel=26, last_seq=last_seq)
                    # Noise-immune gain threshold: must beat anchor by >= +8% AND >= +12 absolute sharpness points!
                    if sc > max(s_anchor * 1.08, s_anchor + 12.0):
                        best_z, best_s = az, sc
                        chosen_dir = try_dir
                        break

                if chosen_dir != 0 and not self._hold_focus_stop.is_set():
                    with self._lock:
                        self._hold_focus_state = "CLIMB+" if chosen_dir > 0 else "CLIMB-"
                    ramp_z, ramp_s, last_seq = self._ramp_to_peak_z(
                        best_z,
                        best_s,
                        chosen_dir,
                        max_excursion,
                        eff_lo,
                        eff_hi,
                        subj_bbox,
                        climb_vel=climb_vel,
                        stop_event=self._hold_focus_stop,
                        last_seq=last_seq,
                    )
                    # Tight single-direction 3-point settle eliminates Z backlash & locks right on peak!
                    if not self._hold_focus_stop.is_set():
                        final_z, final_s = self._fine_polish_z(ramp_z, obj_name, eff_lo, eff_hi, bbox=subj_bbox)
                        last_climb_dir = chosen_dir
                        converged_backoff_s = 0.0
                    else:
                        final_z, final_s = ramp_z, ramp_s
                else:
                    # Neither direction improved focus -> return smoothly to z_anchor on +Z flank and STOP hunting!
                    last_climb_dir = 0
                    converged_backoff_s = 4.0 if converged_backoff_s <= 0.0 else min(16.0, converged_backoff_s * 2.0)
                    if not self._hold_focus_stop.is_set():
                        cur_ret, _m_r, _t_r = self.stage.read_axis_live("Z")
                        if z_bl > 0.0 and cur_ret > (z_anchor + 0.5):
                            self.stage.move_axis_and_wait(
                                "Z", max(eff_lo, z_anchor - (z_bl + 3.0)),
                                profile_velocity=42, profile_acceleration=15, goal_pwm=420, timeout_s=3.5, tol_deg=1.0,
                            )
                        final_z, final_s, last_seq = self._measure_settled_sharpness(z_anchor, subj_bbox, vel=24, last_seq=last_seq)
                    else:
                        final_z, final_s = z_anchor, s_anchor

                if not self._hold_focus_stop.is_set():
                    # Always anchor ref_sharp to ACTUAL settled sharpness (never mid-motion peak -> zero fake re-triggers!)
                    sharp_ema = final_s
                    ref_sharp = final_s
                    last_cmd_mono = time.monotonic()
                    stable_frames = 0
                    min_learn_s = 190.0 if subj_bbox is not None else 110.0
                    if ref_sharp >= min_learn_s:
                        p_end = self.stage.get_positions_snapshot()
                        with self._lock:
                            self._record_tilt_lock_locked(
                                float(p_end.get("X") or 0.0),
                                float(p_end.get("Y") or 0.0),
                                float(final_z),
                            )
                        self.stage.record_focus_sample(float(final_z), reset=False)
                ui_state = "LOCKED" if (converged_backoff_s > 0.0 or sharp_ema >= (165.0 if subj_bbox is not None else 35.0)) else "SOFT"
            else:
                ui_state = "LOCKED" if (converged_backoff_s > 0.0 or sharp_ema >= (165.0 if subj_bbox is not None else 35.0)) else "SOFT"
                stable_frames += 1
                min_learn_s = 190.0 if subj_bbox is not None else 110.0
                if stable_frames == 12 and z_cur is not None and sharp_ema >= min_learn_s:
                    with self._lock:
                        self._record_tilt_lock_locked(
                            float(pos_now.get("X") or 0.0),
                            float(pos_now.get("Y") or 0.0),
                            float(z_cur),
                        )
                    self.stage.record_focus_sample(float(z_cur), reset=False)

            pred_now = self._predict_z_direction(bgr, bbox=subj_bbox)
            with self._lock:
                self._hold_focus_sharpness = sharp_ema
                self._hold_focus_state = ui_state
                if self._defocus_cue_slope != 0:
                    self._signed_z_pred = "+Z" if pred_now > 0 else ("-Z" if pred_now < 0 else "0")

            self._hold_focus_stop.wait(0.06)

    def _ensure_worker_locked(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        t = threading.Thread(target=self._vision_loop, name="autoscope-vision", daemon=True)
        self._worker = t
        t.start()

    def _stop_worker_locked(self) -> None:
        self._stop_event.set()
        worker = self._worker
        self._worker = None
        if worker is not None and worker is not threading.current_thread():
            self._lock.release()
            try:
                worker.join(timeout=2.0)
            finally:
                self._lock.acquire()

    def _build_patrol_grid_locked(self) -> None:
        """Build a local-first expanding spiral around the current sharp zone, followed by full-slide serpentine.

        Starting locally (~2 FOV hops) keeps the slide focal plane razor-sharp with <0.8s moves and lets
        AutoScope harvest teeming regions immediately before expanding smoothly across the entire slide.
        Never actuates unmounted/unbounded axes (e.g. Y while unmounted on bench)."""
        st = self.stage.get_status()
        ax_map = {a["name"]: a for a in st["axes"]}
        x_ax, y_ax = ax_map["X"], ax_map["Y"]
        x_min = x_ax.get("effective_min_deg") if x_ax.get("effective_min_deg") is not None else x_ax.get("min_deg")
        x_max = x_ax.get("effective_max_deg") if x_ax.get("effective_max_deg") is not None else x_ax.get("max_deg")
        y_min = y_ax.get("effective_min_deg") if y_ax.get("effective_min_deg") is not None else y_ax.get("min_deg")
        y_max = y_ax.get("effective_max_deg") if y_ax.get("effective_max_deg") is not None else y_ax.get("max_deg")
        x_ready = bool(x_ax["online"] and x_min is not None and x_max is not None and x_max > x_min)
        y_ready = bool(y_ax["online"] and y_min is not None and y_max is not None and y_max > y_min)

        # Keep autonomous patrol safely inset by 15% from physical/objective limits so minor coupler slip
        # can never drive the slide holder or inlet tube into an objective barrel!
        x_span = (x_max - x_min) if x_ready else 0.0
        y_span = (y_max - y_min) if y_ready else 0.0
        x_pad = max(4.0, x_span * 0.15)
        y_pad = max(6.0, y_span * 0.15)
        safe_x_lo = (x_min + x_pad) if (x_ready and x_span > (2.0 * x_pad + 4.0)) else (0.5 * (x_min + x_max) if x_ready else None)
        safe_x_hi = (x_max - x_pad) if (x_ready and x_span > (2.0 * x_pad + 4.0)) else (0.5 * (x_min + x_max) if x_ready else None)
        safe_y_lo = (y_min + y_pad) if (y_ready and y_span > (2.0 * y_pad + 4.0)) else (0.5 * (y_min + y_max) if y_ready else None)
        safe_y_hi = (y_max - y_pad) if (y_ready and y_span > (2.0 * y_pad + 4.0)) else (0.5 * (y_min + y_max) if y_ready else None)

        pts: list[tuple[Optional[float], Optional[float]]] = []
        z_hints: dict[tuple[float, float], float] = {}
        cal_all = self.stage.get_calibration()
        obj_name = str(cal_all.get("active_objective", "10x")).strip().lower()
        obj_cfg_p = cal_all.get("objectives", {}).get(obj_name, {})
        hop_x, hop_y = {"4x": (20.0, 16.0), "10x": (11.5, 10.5), "40x": (3.0, 2.8), "100x": (1.2, 1.2)}.get(obj_name, (11.5, 10.5))

        def _append_unique(xv: Optional[float], yv: Optional[float], min_sep: float = 3.5) -> None:
            if xv is None and yv is None:
                return
            rx = round(float(xv), 2) if xv is not None else None
            ry = round(float(yv), 2) if yv is not None else None
            for px, py in pts:
                dx = abs((rx - px)) if (rx is not None and px is not None) else 0.0
                dy = abs((ry - py)) if (ry is not None and py is not None) else 0.0
                if math.hypot(dx, dy) < min_sep:
                    return
            pts.append((rx, ry))

        cur_x = x_ax.get("position_deg")
        cur_y = y_ax.get("position_deg")
        cx_a = float(np.clip(cur_x, safe_x_lo, safe_x_hi)) if (cur_x is not None and safe_x_lo is not None and safe_x_hi is not None) else safe_x_lo
        cy_a = float(np.clip(cur_y, safe_y_lo, safe_y_hi)) if (cur_y is not None and safe_y_lo is not None and safe_y_hi is not None) else safe_y_lo

        # 0) Map-Seeded Biological Hotspot Queue (for 40x/100x and 10x!):
        # Prioritize verified giant organisms & rich biofilm oases from the newest full-slide map
        # (transformed by parcentric XY + tilt Z hints) BEFORE falling back to blind geometric rings!
        # 0) If 40x has tight ceiling headroom (<=40 deg below z_crash_ceiling_deg after multi-hour Z drift),
        # explore the local 2-ring spiral around the CURRENT verified sharp reachable (X, Y) FIRST so AutoScope
        # harvests crisp reachable water immediately instead of flying straight to ceiling-clipped right-half map points!
        cg_b = getattr(self.stage, "z_crash_ceiling_deg", None) or obj_cfg_p.get("z_ceiling_deg")
        z_up_b = int(cal_all.get("z_up_sign", 1))
        cur_z_b = self.stage.get_positions_snapshot().get("Z")
        tight_ceil_40x = bool(
            obj_name == "40x"
            and cg_b is not None
            and cur_z_b is not None
            and ((float(cg_b) - float(cur_z_b)) * (1.0 if z_up_b >= 0 else -1.0)) <= 40.0
        )
        spiral_offsets = (
            (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1),
            (2, 0), (2, 1), (1, 2), (0, 2), (-1, 2), (-2, 1), (-2, 0), (-2, -1),
            (-1, -2), (0, -2), (1, -2), (2, -1), (0, 0),
        )
        if tight_ceil_40x:
            for ox, oy in spiral_offsets:
                tx = float(np.clip(cx_a + ox * hop_x, safe_x_lo, safe_x_hi)) if (cx_a is not None and safe_x_lo is not None and safe_x_hi is not None) else None
                ty = float(np.clip(cy_a + oy * hop_y, safe_y_lo, safe_y_hi)) if (cy_a is not None and safe_y_lo is not None and safe_y_hi is not None) else None
                _append_unique(tx, ty, min_sep=min(hop_x, hop_y) * 0.45)
            # Also sweep the full reachable Y band around cx_a before crossing to potentially ceiling-clipped X!
            if cx_a is not None and safe_x_lo is not None and safe_x_hi is not None and safe_y_lo is not None and safe_y_hi is not None:
                band_xs = sorted({round(float(np.clip(cx_a + dx, safe_x_lo, safe_x_hi)), 2) for dx in (-6.0, -2.0, 2.0, 6.0)})
                band_ys = [round(float(v), 2) for v in np.linspace(safe_y_lo, safe_y_hi, 8)]
                for r_i, yv in enumerate(band_ys):
                    row_bxs = band_xs if (r_i % 2 == 0) else band_xs[::-1]
                    for xv in row_bxs:
                        _append_unique(xv, yv, min_sep=min(hop_x, hop_y) * 0.75)

        z_hint_native: set[tuple[float, float]] = set()
        try:
            scans_root = Path(self.catalog.encounters_dir).parent / "scans"
            if x_ready and y_ready and scans_root.exists():
                par_xy = obj_cfg_p.get("parcentric_xy_deg") or [0.0, 0.0]
                px_off_cross = float(par_xy[0]) if len(par_xy) >= 2 else 0.0
                py_off_cross = float(par_xy[1]) if len(par_xy) >= 2 else 0.0
                # If 40x parcentric hasn't been calibrated yet, use our verified live HS#1 offset (-0.71, -1.93)
                if obj_name == "40x" and abs(px_off_cross) < 0.01 and abs(py_off_cross) < 0.01:
                    px_off_cross, py_off_cross = -0.71, -1.93
                map_cands: list[tuple[float, float, Optional[float], str, bool]] = []
                scan_dirs = [d for d in sorted(scans_root.iterdir(), reverse=True) if d.is_dir()][:12]
                # Prefer native same-objective scans FIRST (0, 0 parcentric offset + exact native Z!),
                # falling back to cross-objective scans (e.g. 10x map -> 40x with parcentric XY) only if none exist.
                native_dirs: list[tuple[Path, dict]] = []
                cross_dirs: list[tuple[Path, dict]] = []
                for sd in scan_dirs:
                    meta_p = sd / "meta.json"
                    meta_d: dict = {}
                    if meta_p.exists():
                        try:
                            meta_d = json.loads(meta_p.read_text(encoding="utf-8", errors="ignore"))
                        except Exception:
                            meta_d = {}
                    if str(meta_d.get("objective") or "").strip().lower() == str(obj_name).strip().lower():
                        native_dirs.append((sd, meta_d))
                    else:
                        cross_dirs.append((sd, meta_d))

                native_cands: list[tuple[float, float, Optional[float], str, bool]] = []
                cross_cands: list[tuple[float, float, Optional[float], str, bool]] = []
                for is_native_pass, dir_bucket, dest_cands in (
                    (True, native_dirs[:2], native_cands),
                    (False, cross_dirs[:4], cross_cands),
                ):
                    px_off = 0.0 if is_native_pass else px_off_cross
                    py_off = 0.0 if is_native_pass else py_off_cross
                    for scan_dir, meta_d in dir_bucket:
                        sp_file = scan_dir / "specimens.json"
                        if sp_file.exists():
                            try:
                                sp_list = json.loads(sp_file.read_text(encoding="utf-8", errors="ignore"))
                            except Exception:
                                sp_list = []
                            if isinstance(sp_list, list):
                                for sp in sp_list:
                                    if not isinstance(sp, dict) or not sp.get("verified", True):
                                        continue
                                    sx_v = sp.get("x_deg")
                                    sy_v = sp.get("y_deg")
                                    if sx_v is None or sy_v is None:
                                        continue
                                    tx_m = float(sx_v) + px_off
                                    ty_m = float(sy_v) + py_off
                                    if safe_x_lo is not None and safe_x_hi is not None and not (safe_x_lo <= tx_m <= safe_x_hi):
                                        continue
                                    if safe_y_lo is not None and safe_y_hi is not None and not (safe_y_lo <= ty_m <= safe_y_hi):
                                        continue
                                    rx_m, ry_m = round(tx_m, 2), round(ty_m, 2)
                                    if (not is_native_pass) and any(
                                        math.hypot(rx_m - ex, ry_m - ey) < 1.8
                                        for ex, ey, _, _, _ in native_cands + dest_cands
                                    ):
                                        continue
                                    sz_v = sp.get("z_deg")
                                    dest_cands.append((rx_m, ry_m, (float(sz_v) if sz_v is not None else None), str(sp.get("label") or ""), is_native_pass))
                                    if (not is_native_pass) and len(dest_cands) >= 16:
                                        break
                        # For native high-mag maps, ALSO harvest top high-AOI sharp biofilm/oasis tiles directly
                        # so 40x Macro Close-Up immediately patrols mapped biological reefs!
                        if is_native_pass and isinstance(meta_d.get("tiles"), list):
                            rich_tiles = sorted(
                                [
                                    t for t in meta_d["tiles"]
                                    if isinstance(t, dict)
                                    and float(t.get("aoi_score", 0.0)) >= 18.0
                                    and float(t.get("sharpness", 0.0)) >= 250.0
                                    and t.get("x_deg") is not None
                                    and t.get("y_deg") is not None
                                ],
                                key=lambda t: float(t.get("aoi_score", 0.0)) * 2.0 + float(t.get("clump_pct", 0.0)) * 12.0,
                                reverse=True,
                            )
                            added_tiles = 0
                            for rt in rich_tiles:
                                tx_m = round(float(rt["x_deg"]), 2)
                                ty_m = round(float(rt["y_deg"]), 2)
                                if safe_x_lo is not None and safe_x_hi is not None and not (safe_x_lo <= tx_m <= safe_x_hi):
                                    continue
                                if safe_y_lo is not None and safe_y_hi is not None and not (safe_y_lo <= ty_m <= safe_y_hi):
                                    continue
                                if any(math.hypot(tx_m - ex, ty_m - ey) < 1.8 for ex, ey, _, _, _ in dest_cands):
                                    continue
                                sz_v = rt.get("z_deg")
                                dest_cands.append((tx_m, ty_m, (float(sz_v) if sz_v is not None else None), "mapped_oasis", True))
                                added_tiles += 1
                                if added_tiles >= 16:
                                    break
                        if dest_cands:
                            break
                # Nearest-neighbor ordering from current XY: native 40x points first, then cross-map bio oases
                if native_cands or cross_cands:
                    ref_x = float(cur_x) if cur_x is not None else float(cx_a or 0.0)
                    ref_y = float(cur_y) if cur_y is not None else float(cy_a or 0.0)
                    ordered_map: list[tuple[float, float, Optional[float], str, bool]] = []
                    for bucket in (native_cands, cross_cands):
                        rem = list(bucket)
                        while rem:
                            best_i = min(range(len(rem)), key=lambda i: math.hypot(rem[i][0] - ref_x, rem[i][1] - ref_y))
                            pick = rem.pop(best_i)
                            ordered_map.append(pick)
                            ref_x, ref_y = pick[0], pick[1]
                    for tx_m, ty_m, sz_m, _lbl_m, is_nat_m in ordered_map:
                        _append_unique(tx_m, ty_m, min_sep=1.8 if obj_name in ("40x", "100x") else 5.0)
                        if sz_m is not None:
                            z_hints[(tx_m, ty_m)] = sz_m
                            if is_nat_m:
                                z_hint_native.add((tx_m, ty_m))
        except Exception:
            pass

        # 1) Local spiral centered on the current sharp biological FOV (4 cardinal hops on 10x so
        #    slide-wide serpentine sweeps diverse habitats promptly; 2 rings on 40x/100x for dense reefs)
        local_spiral = ((1, 0), (0, 1), (-1, 0), (0, -1)) if obj_name == "10x" else spiral_offsets
        for ox, oy in local_spiral:
            tx = float(np.clip(cx_a + ox * hop_x, safe_x_lo, safe_x_hi)) if (cx_a is not None and safe_x_lo is not None and safe_x_hi is not None) else None
            ty = float(np.clip(cy_a + oy * hop_y, safe_y_lo, safe_y_hi)) if (cy_a is not None and safe_y_lo is not None and safe_y_hi is not None) else None
            _append_unique(tx, ty, min_sep=min(hop_x, hop_y) * 0.45)

        # 2) Full-slide serpentine sweep so long unattended runs explore every quadrant.
        # For high-mag (40x/100x), inset blind serpentine deeper (22% vs 15%) to stay inside
        # the clean wet optical channel and away from corner plastic/diffuser ridges.
        serp_x_lo, serp_x_hi = safe_x_lo, safe_x_hi
        serp_y_lo, serp_y_hi = safe_y_lo, safe_y_hi
        if obj_name in ("40x", "100x"):
            if x_ready:
                serp_x_pad = max(4.0, x_span * 0.22)
                if x_span > (2.0 * serp_x_pad + 4.0):
                    serp_x_lo = x_min + serp_x_pad
                    serp_x_hi = x_max - serp_x_pad
            if y_ready:
                serp_y_pad = max(6.0, y_span * 0.22)
                if y_span > (2.0 * serp_y_pad + 4.0):
                    serp_y_lo = y_min + serp_y_pad
                    serp_y_hi = y_max - serp_y_pad
        xs: list[Optional[float]] = (
            [round(float(v), 2) for v in np.linspace(serp_x_lo, serp_x_hi, 5)]
            if (serp_x_lo is not None and serp_x_hi is not None and serp_x_hi > serp_x_lo + 1.0)
            else ([round(float(serp_x_lo), 2)] if serp_x_lo is not None else [None])
        )
        ys: list[Optional[float]] = (
            [round(float(v), 2) for v in np.linspace(serp_y_lo, serp_y_hi, 4)]
            if (serp_y_lo is not None and serp_y_hi is not None and serp_y_hi > serp_y_lo + 1.0)
            else ([round(float(serp_y_lo), 2)] if serp_y_lo is not None else [None])
        )
        for row_i, yv in enumerate(ys):
            row_xs = xs if (row_i % 2 == 0) else xs[::-1]
            for xv in row_xs:
                _append_unique(xv, yv, min_sep=4.5)

        self._patrol_waypoints = pts
        self._patrol_waypoint_z_hints = z_hints
        self._patrol_waypoint_z_hint_native = z_hint_native
        self._patrol_xy_bounds = (safe_x_lo, safe_x_hi, safe_y_lo, safe_y_hi)
        self._patrol_idx = 0
        self._patrol_sharp_pts = []
        self._patrol_upper_plane_pts = []
        self._patrol_lower_plane_pts = []
        self._patrol_ceil_clipped_pts = []
        self._patrol_ceil_clip_streak = 0
        self._patrol_no_upper_below = False
        self._patrol_empty_lower_streak = 0
        self._patrol_skip_empty_lower = False

    # ------------------------------------------------------------------
    # Automated Camera-to-Stage Optical Calibration (Dust-Immune NCC)
    # ------------------------------------------------------------------
    def run_xy_calibration(self, test_step_deg: float = 4.0) -> dict:
        """Move X and Y slightly, measure exact pixel displacement via dust-immune median-filtered NCC,
        and compute the canonical 1280px 2x2 deg_per_px_matrix automatically (handles rotation & inversion)."""
        if not self.camera.get_status()["streaming"]:
            raise RuntimeError("Start the Server (OpenCV) camera feed before calibrating.")
        if not self.stage.get_status()["connected"]:
            raise RuntimeError("Connect the U2D2 stage controller before calibrating.")

        with self._lock:
            self._calibrating = True
            self._auto_state = "CALIBRATING"

        try:
            obj_name = self.stage.get_calibration().get("active_objective", "10x")
            # Auto-adapt default 4.0 deg UI button to active objective's FOV scale so the
            # optical shift stays cleanly inside the NCC search window (~150-190 px @ 1280w).
            eff_step = float(test_step_deg)
            if abs(eff_step - 4.0) < 0.05:
                eff_step = {"4x": 2.2, "10x": 0.90, "40x": 0.25, "100x": 0.11}.get(obj_name, 0.90)

            def _grab_bgr() -> np.ndarray:
                seq0, _ts0, _ = self.camera.get_latest_bgr()
                _s1, _t1, frame = self.camera.wait_for_bgr_frame(seq0, timeout_s=0.8)
                if frame is None:
                    _s2, _t2, frame = self.camera.get_latest_bgr()
                if frame is None:
                    raise RuntimeError("No camera frame available.")
                return frame.copy()

            def _fresh_pos(axis: str) -> float:
                """Blocking fresh axis position from stage.get_status()['axes'] (never stale try-lock snapshot)."""
                try:
                    st_full = self.stage.get_status()
                    for ax_d in (st_full.get("axes") or []):
                        if isinstance(ax_d, dict) and ax_d.get("name") == axis and ax_d.get("position_deg") is not None:
                            return float(ax_d["position_deg"])
                except Exception:
                    pass
                pos_fb = self.stage.get_positions_snapshot().get(axis)
                return float(pos_fb if pos_fb is not None else 0.0)

            def _wait_axis(axis: str, timeout: float = 5.0) -> float:
                time.sleep(0.35)
                t0 = time.monotonic()
                last = None
                still = 0
                while (time.monotonic() - t0) < timeout:
                    pos = _fresh_pos(axis)
                    mov = self.stage.get_motion_flags().get(axis, False)
                    if not mov and last is not None and abs(pos - last) < 0.04:
                        still += 1
                        if still >= 3:
                            time.sleep(0.24)
                            pos_after = _fresh_pos(axis)
                            if abs(pos_after - pos) < 0.04:
                                return pos_after
                            last = pos_after
                            still = 0
                            continue
                    else:
                        still = 0
                    last = pos
                    time.sleep(0.10)
                return _fresh_pos(axis)

            def _grab_settled(axis: str) -> tuple[float, np.ndarray]:
                """Ensure encoder reading & captured frame correspond to the same settled mechanical position."""
                p_pre = _wait_axis(axis)
                img = _grab_bgr()
                p_post = _fresh_pos(axis)
                if abs(p_post - p_pre) > 0.04:
                    time.sleep(0.25)
                    p_pre = _wait_axis(axis)
                    img = _grab_bgr()
                    p_post = _fresh_pos(axis)
                return 0.5 * (p_pre + p_post), img

            def _hp_480(img: np.ndarray) -> np.ndarray:
                h, w = img.shape[:2]
                sw = 480 if obj_name in ("40x", "100x") else 420
                sc = float(sw) / float(w)
                sh = max(64, int(round(h * sc)))
                g = cv2.cvtColor(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                # Median blur erases 1-3 px static sensor dust so NCC tracks only biological features.
                g = cv2.medianBlur(g, 5).astype(np.float32)
                g -= cv2.GaussianBlur(g, (31, 31), 0)
                return g

            def _ncc_hp_1280(
                ha: np.ndarray, hb: np.ndarray, mx_frac: float = 0.24, my_frac: float = 0.28
            ) -> tuple[float, float, float]:
                sh, sw = ha.shape[:2]
                mx, my = int(sw * mx_frac), int(sh * my_frac)
                tpl = ha[my : sh - my, mx : sw - mx]
                if float(np.std(tpl)) < 0.20 or float(np.std(hb)) < 0.20:
                    return 0.0, 0.0, 0.0
                res = cv2.matchTemplate(hb, tpl, cv2.TM_CCOEFF_NORMED)
                _minv, maxv, _minl, maxl = cv2.minMaxLoc(res)
                px, py = float(maxl[0]), float(maxl[1])
                if 0 < maxl[0] < res.shape[1] - 1:
                    a, b, c = res[maxl[1], maxl[0] - 1], res[maxl[1], maxl[0]], res[maxl[1], maxl[0] + 1]
                    d = a - 2.0 * b + c
                    if abs(d) > 1e-6:
                        px += 0.5 * (a - c) / d
                if 0 < maxl[1] < res.shape[0] - 1:
                    a, b, c = res[maxl[1] - 1, maxl[0]], res[maxl[1], maxl[0]], res[maxl[1] + 1, maxl[0]]
                    d = a - 2.0 * b + c
                    if abs(d) > 1e-6:
                        py += 0.5 * (a - c) / d
                to_1280 = 1280.0 / float(sw)
                return float((px - mx) * to_1280), float((py - my) * to_1280), float(maxv)

            def _ncc_shift_1280(img_a: np.ndarray, img_b: np.ndarray) -> tuple[float, float, float]:
                return _ncc_hp_1280(_hp_480(img_a), _hp_480(img_b), mx_frac=0.30, my_frac=0.30)

            def _measure_shift(axis: str, step: float) -> tuple[float, float, float]:
                p_start = _fresh_pos(axis)
                # Full rack backlash pre-load (3.5 deg): guarantees + flank is 100% engaged on both X & Y
                # (~2.1 deg rack deadband on Y) before measuring optical scale!
                preload = 4.0
                self.stage.move_abs(axis, p_start - preload)
                _wait_axis(axis)
                self.stage.move_abs(axis, p_start)
                p_a = _wait_axis(axis)

                if obj_name in ("40x", "100x"):
                    # Continuous-Glide Optical Odometry (zero stop-start stiction + static sensor-dust cancellation):
                    # Glide slowly (vel=1 = 1.374 deg/s => ~75 px/frame @ 14.4 FPS) over +1.00 deg,
                    # recording frames into RAM, subtracting spatially-sampled static background/dust,
                    # and chaining overlapping keyframes offline (52% x 44% template).
                    warmup = 0.50 if obj_name == "40x" else 0.20
                    span = 1.00 if obj_name == "40x" else 0.45
                    min_span = 0.60 if obj_name == "40x" else 0.25
                    self.stage.move_abs(axis, p_a + warmup)
                    p_0, f_0 = _grab_settled(axis)

                    frames_hp: list[np.ndarray] = [_hp_480(f_0)]
                    frame_positions: list[float] = [p_0]
                    target_end = p_0 + span
                    seq_cur, _ts0, _ = self.camera.get_latest_bgr()
                    try:
                        if hasattr(self.stage, "start_synchronized_glide"):
                            self.stage.start_synchronized_glide({axis: target_end}, {axis: 1}, accel=4)
                        else:
                            self.stage.move_abs(axis, target_end)

                        t_glide0 = time.monotonic()
                        last_pos = p_0
                        still_start: Optional[float] = None
                        while (time.monotonic() - t_glide0) < 4.5:
                            seq_n, _ts_n, fr = self.camera.wait_for_bgr_frame(seq_cur, timeout_s=0.14)
                            pos = _fresh_pos(axis)
                            if fr is not None and seq_n != seq_cur:
                                seq_cur = seq_n
                                frames_hp.append(_hp_480(fr))
                                frame_positions.append(pos)
                            now = time.monotonic()
                            if abs(pos - last_pos) < 0.04:
                                if still_start is None:
                                    still_start = now
                            else:
                                still_start = None
                            last_pos = pos
                            elapsed = now - t_glide0
                            if (
                                elapsed >= 0.55
                                and still_start is not None
                                and (now - still_start) >= 0.55
                                and (
                                    abs(pos - target_end) <= 0.30
                                    or abs(pos - p_0) >= 0.50 * span
                                    or elapsed >= 2.2
                                )
                            ):
                                break
                    finally:
                        if hasattr(self.stage, "restore_axis_profiles"):
                            self.stage.restore_axis_profiles((axis,))

                    p_end, f_final = _grab_settled(axis)
                    frames_hp.append(_hp_480(f_final))
                    frame_positions.append(p_end)
                    self.stage.move_abs(axis, p_start)
                    _wait_axis(axis)

                    d_act = p_end - p_0
                    if abs(d_act) < min_span:
                        raise RuntimeError(
                            f"Axis {axis} insufficient glide baseline ({d_act:+.2f}°, {len(frames_hp)} frames). "
                            "Check limits or servo connection."
                        )

                    # Spatially-uniform static-pattern cancellation: sample distinct stage positions so tail pause
                    # frames cannot bias the pixelwise median, then erase static sensor dust & vignette shading!
                    min_bg_step = 0.09 if obj_name == "40x" else 0.04
                    bg_samples: list[np.ndarray] = []
                    last_bg_p: Optional[float] = None
                    for fh, fp in zip(frames_hp, frame_positions):
                        if last_bg_p is None or abs(fp - last_bg_p) >= min_bg_step:
                            bg_samples.append(fh)
                            last_bg_p = fp
                    if len(bg_samples) >= 5:
                        bg_static = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.float32)
                        frames_hp = [f - bg_static for f in frames_hp]

                    # Offline keyframe-chained NCC across captured glide frames (mx=0.24, my=0.28 => +/-307x +/-202y margin)
                    M = len(frames_hp) - 1
                    anchor = 0
                    sum_dx = 0.0
                    sum_dy = 0.0
                    last_good: tuple[float, float, float, int] = (0.0, 0.0, 1.0, 0)
                    hops_used = 0
                    min_r = 1.0
                    r_min = 0.28

                    i = 1
                    while i <= M:
                        dx, dy, r = _ncc_hp_1280(frames_hp[anchor], frames_hp[i], mx_frac=0.24, my_frac=0.28)
                        if r >= r_min and abs(dx) <= 275.0 and abs(dy) <= 178.0:
                            last_good = (dx, dy, r, i)
                            if math.hypot(dx, dy) >= 85.0 or i == M:
                                sum_dx += dx
                                sum_dy += dy
                                hops_used += 1
                                min_r = min(min_r, r)
                                anchor = i
                                last_good = (0.0, 0.0, 1.0, i)
                            i += 1
                            continue
                        if last_good[3] > anchor:
                            sum_dx += last_good[0]
                            sum_dy += last_good[1]
                            hops_used += 1
                            min_r = min(min_r, last_good[2])
                            anchor = last_good[3]
                            last_good = (0.0, 0.0, 1.0, anchor)
                            continue
                        if (i + 1) <= M:
                            dx_s, dy_s, r_s = _ncc_hp_1280(frames_hp[anchor], frames_hp[i + 1], mx_frac=0.24, my_frac=0.28)
                            if r_s >= 0.40 and abs(dx_s) <= 275.0 and abs(dy_s) <= 178.0:
                                i += 1
                                continue
                        raise RuntimeError(
                            f"Could not track glide NCC for {axis} at frame {i}/{M} "
                            f"(r={r:.2f}, dx={dx:+.0f}, dy={dy:+.0f}, hops={hops_used}, d={d_act:+.2f}°). "
                            "Move onto textured biofilm in focus and retry."
                        )

                    if anchor < M:
                        dx_f, dy_f, r_f = _ncc_hp_1280(frames_hp[anchor], frames_hp[M], mx_frac=0.24, my_frac=0.28)
                        if r_f < r_min or abs(dx_f) > 275.0 or abs(dy_f) > 178.0:
                            raise RuntimeError(
                                f"Could not close final glide hop for {axis} ({anchor}->{M}, r={r_f:.2f}, d={d_act:+.2f}°)."
                            )
                        sum_dx += dx_f
                        sum_dy += dy_f
                        hops_used += 1
                        min_r = min(min_r, r_f)

                    if math.hypot(sum_dx, sum_dy) < 120.0:
                        raise RuntimeError(
                            f"Optical glide shift too small for {axis} ({sum_dx:+.0f},{sum_dy:+.0f}px over {d_act:+.2f}°, "
                            f"hops={hops_used}, min_r={min_r:.2f})."
                        )
                    return float(sum_dx), float(sum_dy), float(d_act)

                before = _grab_bgr()
                self.stage.move_abs(axis, p_a + step)
                p_b = _wait_axis(axis)
                after = _grab_bgr()
                self.stage.move_abs(axis, p_start)
                _wait_axis(axis)

                d_act = p_b - p_a
                if abs(d_act) < 0.12:
                    raise RuntimeError(
                        f"Axis {axis} barely moved ({d_act:+.2f}°). Check limits or increase test_step_deg."
                    )
                dx_px, dy_px, resp = _ncc_shift_1280(before, after)
                if resp < 0.25 or math.hypot(dx_px, dy_px) < 4.0:
                    raise RuntimeError(
                        f"Could not detect optical shift for {axis} ({dx_px:.1f}, {dy_px:.1f} px, NCC={resp:.2f}). "
                        "Make sure a textured slide/specimen is in focus!"
                    )
                return float(dx_px), float(dy_px), float(d_act)

            dx_x, dy_x, dact_x = _measure_shift("X", eff_step)
            dx_y, dy_y, dact_y = _measure_shift("Y", eff_step)

            # Viewport shift per +1 deg stage move (negated feature shift) at canonical 1280px width
            from .stitcher import orthogonalize_xy_calibration

            vx_cal = np.array([-dx_x / dact_x, -dy_x / dact_x], dtype=np.float64)
            vy_cal = np.array([-dx_y / dact_y, -dy_y / dact_y], dtype=np.float64)
            vx_mag = float(np.linalg.norm(vx_cal))
            vy_mag = float(np.linalg.norm(vy_cal))
            iso_meas = max(vx_mag, vy_mag) / max(1e-6, min(vx_mag, vy_mag))
            orth_res = orthogonalize_xy_calibration(vx_cal, vy_cal, max_skew_deg=6.0, max_iso_ratio=1.75)
            if orth_res is None:
                raise RuntimeError(
                    f"XY optical calibration rejected (|vx|={vx_mag:.0f}, |vy|={vy_mag:.0f} px/deg, iso={iso_meas:.2f} | "
                    f"X:{dx_x:+.0f},{dy_x:+.0f}px/{dact_x:.2f}° | Y:{dx_y:+.0f},{dy_y:+.0f}px/{dact_y:.2f}°). "
                    "Move onto static in-focus debris away from bubbles and retry."
                )
            inv_J = orth_res["mat_deg_per_px"]
            matrix = [[round(float(inv_J[0, 0]), 6), round(float(inv_J[0, 1]), 6)],
                      [round(float(inv_J[1, 0]), 6), round(float(inv_J[1, 1]), 6)]]

            cal = self.stage.update_calibration(deg_per_px_matrix=matrix, calibrated=True)
            iso_r = float(orth_res.get("iso_ratio", iso_meas))
            self._log(
                "ok",
                f"{obj_name} XY cal OK (raw skew={orth_res['skew_deg']:.1f}°->0.0° |vx|={vx_mag:.0f} |vy|={vy_mag:.0f} iso={iso_r:.3f} | "
                f"X:{dact_x:+.2f}°→{dx_x:+.0f},{dy_x:+.0f}px | Y:{dact_y:+.2f}°→{dx_y:+.0f},{dy_y:+.0f}px)",
            )
            return {
                "calibration": cal,
                "raw_skew_deg": round(float(orth_res["skew_deg"]), 2),
                "iso_ratio": round(iso_r, 3),
                "vx_px_per_deg": round(vx_mag, 1),
                "vy_px_per_deg": round(vy_mag, 1),
                "measured_shifts_px": {"X": [round(dx_x, 1), round(dy_x, 1)], "Y": [round(dx_y, 1), round(dy_y, 1)]},
                "actual_steps_deg": {"X": round(dact_x, 3), "Y": round(dact_y, 3)},
            }
        finally:
            with self._lock:
                self._calibrating = False
                self._auto_state = "PATROL" if self._mode == "autonomous" else ("OBSERVE" if self._mode != "off" else "IDLE")

    # ------------------------------------------------------------------
    # Main Real-Time Vision & Visual Servoing Thread
    # ------------------------------------------------------------------
    def _vision_loop(self) -> None:
        """Resilient outer supervisor around `_vision_loop_inner` so a transient CV/frame
        exception can NEVER permanently kill the `autoscope-vision` worker thread!"""
        while not self._stop_event.is_set():
            try:
                self._vision_loop_inner()
            except Exception as exc:
                self._log("error", f"Vision loop recovered from exception: {exc}")
                try:
                    self.tracker.reset()
                except Exception:
                    pass
                self._stop_event.wait(0.25)

    def _vision_loop_inner(self) -> None:
        last_seq = -1
        loop_times: deque[float] = deque(maxlen=20)
        last_frame_mono = time.monotonic()
        border_clip_streak = 0
        rec_soft_streak = 0
        rec_idle_streak = 0
        z_rec_soft_streak = 0
        recent_recorded_tracks: dict[int, float] = {}  # track_id -> mono_ts cooldown (prevents duplicate fragments!)
        zombie_blacklist: dict[int, float] = {}  # track_id -> expiry mono_ts (blocks re-locking static biofilm clumps!)
        prev_headings: dict[int, tuple[float, float]] = {}  # track_id -> (heading_rad, last_turn_mono)
        prev_slide_exp: Optional[tuple[float, float]] = None

        while not self._stop_event.is_set():
            if not self.camera.get_status()["streaming"]:
                time.sleep(0.15)
                continue

            seq, ts, bgr = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.25)
            if bgr is None or seq == last_seq:
                continue
            last_seq = seq

            now_mono = time.monotonic()
            self._last_vision_tick_mono = now_mono
            dt = max(0.01, min(0.5, now_mono - last_frame_mono))
            last_frame_mono = now_mono
            loop_times.append(now_mono)
            if len(loop_times) >= 2 and (loop_times[-1] - loop_times[0]) > 0:
                v_fps = (len(loop_times) - 1) / (loop_times[-1] - loop_times[0])
            else:
                v_fps = 0.0

            with self._lock:
                if self._calibrating or self._mode == "off":
                    continue
                mode = self._mode
                auto_record = self._auto_record
                z_chase = self._z_chase_enabled

            # Periodic 2-week health guards (thermal cooldown, disk space, U2D2 bus auto-reconnect, & maintenance)
            safety_paused_now = False
            if (now_mono - self._last_safety_poll_mono) >= 5.0:
                self._last_safety_poll_mono = now_mono
                try:
                    st_health = self.stage.get_status()
                except Exception:
                    st_health = {"connected": False, "online_count": 0, "axes": []}
                thermal_p = self.check_thermal_guard(st_health, now_mono=now_mono)
                bus_bad = mode == "autonomous" and (
                    (not st_health.get("connected")) or int(st_health.get("online_count", 0)) < 3
                )
                if bus_bad:
                    if self._bus_degraded_since_mono <= 0.0:
                        self._bus_degraded_since_mono = now_mono
                    self._bus_offline_paused = True
                    self._auto_state = "BUS-RECOVER"
                    if (now_mono - self._bus_degraded_since_mono) >= 45.0 and (
                        now_mono - self._last_bus_reconnect_mono
                    ) >= 300.0:
                        self._last_bus_reconnect_mono = now_mono
                        self._bus_reconnect_attempts += 1
                        try:
                            relay_p = self.relay.get_status().get("port") if hasattr(self.relay, "get_status") else None
                            self.stage.connect(exclude_port=relay_p)
                            self._log("ok", f"Bus watchdog reconnected U2D2 cleanly (attempt #{self._bus_reconnect_attempts})")
                        except Exception as exc:
                            self._log("warn", f"Bus watchdog reconnect attempt #{self._bus_reconnect_attempts} failed: {exc}")
                else:
                    if self._bus_offline_paused:
                        self._log("ok", "Bus watchdog: 3/3 axes back online — resuming patrol")
                    self._bus_degraded_since_mono = 0.0
                    self._bus_offline_paused = False

                if (now_mono - self._last_disk_check_mono) >= 600.0 and hasattr(self.catalog, "get_disk_health"):
                    self._last_disk_check_mono = now_mono
                    try:
                        dh = self.catalog.get_disk_health(min_free_gb=float(self._longrun.get("min_free_disk_gb", 15.0)))
                        self._last_disk_health = dh
                        was_ld = self._low_disk_guard_active
                        self._low_disk_guard_active = bool(dh.get("low_disk_guard_active"))
                        if self._low_disk_guard_active and not was_ld:
                            self._log("warn", f"Low-disk guard ACTIVE: {dh.get('free_gb', 0):.1f} GB < {dh.get('min_free_gb', 15):.0f} GB — pausing new recordings")
                    except Exception:
                        pass

                if mode == "autonomous" and self._longrun.get("enabled") and (now_mono - self._last_longrun_maint_mono) >= 60.0:
                    self._last_longrun_maint_mono = now_mono
                    cam_h = self.camera.get_status()
                    threading.Thread(
                        target=self.run_longrun_maintenance_step,
                        kwargs={"stage_st": st_health, "cam_st": cam_h},
                        name="autoscope-longrun-maint",
                        daemon=True,
                    ).start()

            safety_paused_now = bool(self._thermal_pause_active or self._bus_offline_paused)
            if self._low_disk_guard_active:
                auto_record = False

            motion = self.stage.get_motion_flags()
            xy_moving = bool(motion.get("X") or motion.get("Y"))
            if xy_moving:
                self._last_xy_moving_mono = now_mono
            with self._lock:
                z_moving = bool(motion.get("Z") or self._focus_busy)
            if z_moving:
                self._last_z_moving_mono = now_mono
            if not z_moving:
                self._update_user_roi_from_frame(bgr)
            h, w = bgr.shape[:2]
            res_scale = max(0.25, float(w) / 1280.0)
            area_scale = res_scale * res_scale
            with self._lock:
                self._last_frame_w = int(w)
                self._last_frame_h = int(h)
            cal = self.stage.get_calibration()
            obj_name = cal["active_objective"]
            obj_prof = get_objective_vision_profile(obj_name)
            self.tracker.min_area_px_full = float(obj_prof["min_area_px"]) * area_scale
            self.tracker.max_area_px_full = float(obj_prof.get("max_area_px", 140000.0)) * area_scale
            self._kp_xy = float(obj_prof["kp_xy"])
            self._max_step_deg = float(obj_prof["max_step_deg"])
            obj_cfg = cal["objectives"][obj_name]
            # Stored calibration is referenced to 1280x720; automatically scale for native 1080p / 4K!
            um_per_px = float(obj_cfg.get("um_per_px", 0.65)) / res_scale
            mat = np.array(obj_cfg.get("deg_per_px_matrix", [[0.012, 0.0], [0.0, 0.012]]), dtype=np.float64) / res_scale

            # Fast frosted-diffuser guard (<1.5 ms, darkfield-safe via 5x5 Gaussian macro_ratio):
            # blocks uniform frosted condenser glass grain while NEVER suppressing teeming biological planes!
            _fm = analyze_focus_frame(bgr, objective=obj_name)
            on_frosted_diffuser = bool(_fm["is_diffuser"])
            scene_sharp_now = float(_fm["specimen_score"])
            if not self._hold_focus_enabled and not self._focus_busy:
                self._hold_focus_sharpness = scene_sharp_now

            # 40x/100x Soft-Scene Self-Heal Watchdog:
            # If high-mag live view drifts into blur (e.g. specimen_score < max(450, 0.32 * peak_at_xy)
            # with zero sharp tracks) for >= 14 s while idle & not recording, trigger a bounded local
            # direction-first quick_focus (±20° bubble) in a background thread so view never stays blurry!
            pos_now_w = self.stage.get_positions_snapshot()
            if obj_name in ("40x", "100x") and mode in ("track_live", "autonomous"):
                cur_xy_w = (float(pos_now_w.get("X") or 0.0), float(pos_now_w.get("Y") or 0.0))
                if self._high_mag_peak_xy is None or math.hypot(
                    cur_xy_w[0] - self._high_mag_peak_xy[0], cur_xy_w[1] - self._high_mag_peak_xy[1]
                ) > 0.6:
                    self._high_mag_peak_xy = cur_xy_w
                    self._high_mag_peak_scene_sharp = scene_sharp_now
                    self._high_mag_soft_since_mono = 0.0
                else:
                    self._high_mag_peak_scene_sharp = max(self._high_mag_peak_scene_sharp * 0.9995, scene_sharp_now)
                soft_thresh_hm = max(450.0, self._high_mag_peak_scene_sharp * 0.32)
                is_soft_hm = (
                    (not on_frosted_diffuser)
                    and (not self._focus_busy)
                    and (not self.recorder.is_recording)
                    and (not motion.get("X"))
                    and (not motion.get("Y"))
                    and (not motion.get("Z"))
                    and (scene_sharp_now < soft_thresh_hm)
                )
                if is_soft_hm:
                    if self._high_mag_soft_since_mono <= 0.0:
                        self._high_mag_soft_since_mono = now_mono
                    elif (
                        (now_mono - self._high_mag_soft_since_mono) >= 14.0
                        and (now_mono - self._high_mag_last_auto_qf_mono) >= 45.0
                    ):
                        self._high_mag_last_auto_qf_mono = now_mono
                        self._high_mag_soft_since_mono = 0.0
                        self._log(
                            "info",
                            f"{obj_name} Soft-Scene Watchdog: sharp={scene_sharp_now:.0f} < {soft_thresh_hm:.0f} for 14s — running bounded local quick_focus (±20°)",
                        )

                        def _run_hm_heal() -> None:
                            try:
                                r_qf = self.quick_focus(span_deg=40.0, full_range=False)
                                new_z = r_qf.get("z_deg")
                                new_s = float(r_qf.get("sharpness") or 0.0)
                                if new_z is not None and new_s >= 450.0:
                                    self._patrol_anchor_z = float(new_z)
                                    self._high_mag_peak_scene_sharp = max(self._high_mag_peak_scene_sharp, new_s)
                            except Exception as exc:
                                self._log("warn", f"{obj_name} Soft-Scene Watchdog quick_focus skipped: {exc}")

                        threading.Thread(target=_run_hm_heal, name="autoscope-40x-heal", daemon=True).start()
                else:
                    self._high_mag_soft_since_mono = 0.0
            else:
                self._high_mag_soft_since_mono = 0.0

            # Update backlash-aware physical slide observer & per-axis settle clocks (independent X and Y!)
            pos_now = self.stage.get_positions_snapshot()
            self._sync_xy_slide_observer(pos_now, now_mono)
            if motion.get("X"):
                self._axis_last_moving_mono["X"] = now_mono
                self._axis_settle_mono["X"] = max(self._axis_settle_mono["X"], now_mono + 0.24)
            if motion.get("Y"):
                self._axis_last_moving_mono["Y"] = now_mono
                self._axis_settle_mono["Y"] = max(self._axis_settle_mono["Y"], now_mono + 0.24)
            if xy_moving:
                self._xy_settle_after_move_mono = max(self._xy_settle_after_move_mono, now_mono + 0.24)
            sx_exp, sy_exp = self._slide_at_time(now_mono - 0.068)
            # True 165 ms Smith Predictor base position (matches camera exposure + USB + mechanical flex creep lag!)
            # referencing desired_slide_abs to s_cam cancels in-flight double-counting & eliminates creep overshoot!
            sx_cam, sy_cam = self._slide_at_time(now_mono - 0.165)
            expected_shift_px: Optional[tuple[float, float]] = None
            if prev_slide_exp is not None and sx_exp is not None and sy_exp is not None:
                dsx = sx_exp - prev_slide_exp[0]
                dsy = sy_exp - prev_slide_exp[1]
                # If a move just began (<68ms ago), blend in instantaneous slide delta so shift prior never drops to 0!
                if abs(dsx) < 1e-4 and self._xy_slide_pos.get("X") is not None:
                    dsx = 0.5 * (float(self._xy_slide_pos["X"]) - prev_slide_exp[0])
                if abs(dsy) < 1e-4 and self._xy_slide_pos.get("Y") is not None:
                    dsy = 0.5 * (float(self._xy_slide_pos["Y"]) - prev_slide_exp[1])
                if abs(dsx) > 1e-4 or abs(dsy) > 1e-4:
                    try:
                        sh_v = (-np.linalg.inv(mat)) @ np.array([dsx, dsy], dtype=np.float64)
                        sh_m = math.hypot(float(sh_v[0]), float(sh_v[1]))
                        max_sh = 145.0 * res_scale
                        if sh_m > max_sh:
                            sc_sh = max_sh / sh_m
                            sh_v = sh_v * sc_sh
                        expected_shift_px = (float(sh_v[0]), float(sh_v[1]))
                    except Exception:
                        expected_shift_px = None
            if sx_exp is not None and sy_exp is not None:
                prev_slide_exp = (sx_exp, sy_exp)

            with self._lock:
                cur_locked_id = self._locked_id
            tracks, metrics = self.tracker.process(
                bgr,
                ts,
                xy_moving=xy_moving,
                z_moving=z_moving,
                diffuser_blocked=on_frosted_diffuser,
                locked_id=cur_locked_id,
                expected_shift_px=expected_shift_px,
            )

            # Classify every confirmed track's morphotype in real time (<0.2 ms/track) for live HUD & diversity scoring
            directive_taxon = self._agent_directive.get("taxon_label")
            for tr in tracks:
                if tr.hits >= 3:
                    bw_p, bh_p = tr.bbox[2], tr.bbox[3]
                    diam_u = 2.0 * math.sqrt(max(1.0, tr.area_px) / math.pi) * um_per_px
                    ov_lbl = directive_taxon if (self._locked_id is not None and tr.track_id == self._locked_id) else None
                    guess = classify_track_morphology(
                        equiv_diam_um=diam_u,
                        bbox_w_px=bw_p,
                        bbox_h_px=bh_p,
                        speed_um_s=tr.speed_px_s * um_per_px,
                        net_disp_um=tr.net_disp_px * um_per_px,
                        total_travel_um=tr.total_travel_px * um_per_px,
                        um_per_px=um_per_px,
                        override_label=ov_lbl,
                    )
                    tr.taxon_label = guess.label
                    tr.taxon_confidence = guess.confidence
                    tr.taxon_group = guess.group
                    if tr.hits >= 6 and ((tr.speed_px_s * um_per_px) >= 6.0 or (tr.net_disp_px * um_per_px) >= 14.0):
                        self.diversity.record_observation(tr.track_id, guess)

            # Post-pump settle & rapid 2D re-search trigger: whenever Clear Slide finishes pumping fresh water,
            # wait 15.0s for fluid turbulence & thin coverglass flex to calm, clear stale pre-pump Z anchors
            # (forces active visual quick_focus on newly settled glass!), then engage rapid 2D diversity search!
            pump_running = bool(self.relay.get_status().get("running"))
            if self._prev_pump_running and not pump_running:
                self._post_pump_settle_until = now_mono + 15.0
                self._post_pump_search_active = True
                self._patrol_focus_pulled_here = False
                self._patrol_upper_z = None
                self._patrol_lower_z = None
                self._patrol_anchor_z = None
                self._patrol_last_focus_ok = False
                self._patrol_hint_z_bias_upper = None
                self._patrol_hint_z_bias_lower = None
                self._patrol_current_hint_z_native = None
                self._patrol_hint_z_bias_native_upper = None
                self._patrol_upper_plane_pts = []
                self._patrol_lower_plane_pts = []
                self._patrol_ceil_clipped_pts = []
                self._patrol_ceil_clip_streak = 0
                self._patrol_empty_lower_streak = 0
                self._patrol_skip_empty_lower = False
                self._last_clip_saved_mono = now_mono
                self.diversity.reset_for_new_sample()
                try:
                    hs_dir_clr = Path(self.catalog.encounters_dir).parent / "tmp_hotspots"
                    if hs_dir_clr.exists():
                        for old_f in hs_dir_clr.glob("hs_*.jpg"):
                            try:
                                old_f.unlink()
                            except Exception:
                                pass
                except Exception:
                    pass
                self._log("ok", "Slide pump complete -> settling 15.0s & clearing stale Z anchors for active visual refocus")
            self._prev_pump_running = pump_running
            if pump_running or now_mono < self._post_pump_settle_until:
                metrics["suppressed"] = "PUMP/SETTLE"
                tracks = []

            h, w = bgr.shape[:2]
            cx0, cy0 = w * 0.5, h * 0.5

            is_1080p_df_10x = (w >= 1600 and obj_name == "10x" and self._look_mode == "darkfield")
            z_chase_base_min = float(obj_prof.get("sharp_track_min", 950.0))
            # Open-water swim-lane & translucent ciliates often read F=1,400-2,600 while razor sharp in 1080p;
            # cinema_polish verifies exact pixel focus & rejects bokeh in post, so keep start gate responsive!
            sharp_track_min = 1450.0 if is_1080p_df_10x else z_chase_base_min
            clip_start_solo = 1650.0 if is_1080p_df_10x else float(obj_prof.get("clip_start_solo", 1100.0))
            clip_start_multi = 1300.0 if is_1080p_df_10x else float(obj_prof.get("clip_start_multi", 950.0))
            close_enc_um = float(obj_prof.get("close_encounter_um", 125.0))
            group_frame_um = float(obj_prof.get("group_frame_um", 220.0))
            min_diam_um = float(obj_prof.get("min_diam_um", 14.5))

            with self._lock:
                self._tracks = tracks
                self._frame_metrics = metrics
                self._vision_fps = v_fps
                should_learn_z = (
                    not z_moving
                    and not on_frosted_diffuser
                    and any(
                        t.hits >= 6
                        and t.misses == 0
                        and (t.net_disp_px * um_per_px) >= 18.0
                        and t.focus_score >= (sharp_track_min * 0.65)
                        for t in tracks
                    )
                    and (now_mono - self._last_band_learn_mono) >= 3.0
                )
                if should_learn_z:
                    self._last_band_learn_mono = now_mono
            if should_learn_z:
                z_live = self.stage.get_positions_snapshot().get("Z")
                if z_live is not None:
                    self.stage.record_focus_sample(float(z_live), reset=False)

            # Biologically-verified proactive optical working-distance Z-ceiling auto-rezero:
            # ONLY fires on confirmed living motile organisms inside water (never air-side glass or static dust!)
            # so multi-hour Z-coupler gravity slip never locks out long autonomous runs!
            if (
                hasattr(self.stage, "proactive_rezero_z_ceiling")
                and (now_mono - self._last_bio_rezero_check_mono) >= 5.0
                and (now_mono - self._last_bio_rezero_shift_mono) >= 60.0
            ):
                self._maybe_rezero_z_ceiling_from_bio_tracks(
                    tracks=tracks,
                    obj_name=obj_name,
                    um_per_px=um_per_px,
                    now_mono=now_mono,
                    xy_moving=xy_moving,
                    z_moving=z_moving,
                    pump_running=pump_running,
                    on_frosted_diffuser=on_frosted_diffuser,
                )

            with self._lock:
                camp_xy_mode = bool(self._mission.get("camp_xy", False)) and (self._user_locked_id is None)

                # Keep existing lock if track is still alive; otherwise auto-pick best organism
                locked: Optional[TrackedMicrobe] = None
                locked_is_rare = False
                locked_rare_reason = ""
                settled_frames_now = int(metrics.get("settled_frames", 0))
                if self._locked_id is not None:
                    locked = next((t for t in tracks if t.track_id == self._locked_id), None)
                    if locked is not None:
                        locked_is_rare, locked_rare_reason = is_rare_specimen(
                            locked, objective=obj_name, um_per_px=um_per_px
                        )
                    eff_rare_lock = bool(locked_is_rare or self._active_clip_rare or self.recorder.is_rare_recording)
                    fast_init_m = max(self._user_locked_init_spd_um, self._locked_init_spd_um) >= 35.0
                    # Drop fast swimmers cleanly at misses>=7 (~230ms), while giving genuinely rare specimens
                    # extended lost-track hold patience (+1.8 s) so brief dips/pauses never slice a rotifer clip!
                    rare_b = self.get_recording_budget(is_rare=eff_rare_lock)
                    max_lock_misses = (
                        int(rare_b["max_lock_misses_rec"])
                        if self.recorder.is_recording
                        else (
                            int(rare_b["max_lock_misses_idle"])
                            if eff_rare_lock
                            else (7 if (fast_init_m and mode == "track_live") else (10 if mode in ("track_live", "autonomous") else 8))
                        )
                    )
                    if locked is None or locked.misses >= max_lock_misses:
                        # Multi-microbe relay handoff: if we're actively recording and another sharp in-frame
                        # swimmer is visible, hand off lock seamlessly to keep the multi-organism scene rolling!
                        relay_peer = None
                        if self.recorder.is_recording and self.recorder.active_duration_s < 18.0:
                            relay_peer = next(
                                (
                                    t for t in tracks
                                    if t.track_id != self._locked_id
                                    and t.hits >= 15
                                    and t.misses == 0
                                    and t.focus_score >= sharp_track_min
                                    and (t.speed_px_s * um_per_px) >= 12.0
                                    and (t.net_disp_px * um_per_px) >= 32.0
                                    and not (
                                        t.bbox[0] <= 60 or t.bbox[1] <= 48
                                        or (t.bbox[0] + t.bbox[2]) >= (w - 60)
                                        or (t.bbox[1] + t.bbox[3]) >= (h - 48)
                                    )
                                ),
                                None,
                            )
                        if relay_peer is not None:
                            self._locked_id = relay_peer.track_id
                            self._user_locked_id = None
                            self._sluggish_since_mono = 0.0
                            locked = relay_peer
                            border_clip_streak = 0
                            self._log("ok", f"Relay handoff -> #{relay_peer.track_id} ({relay_peer.taxon_label or 'Microbe'})")
                        else:
                            # Out-of-frame re-acquisition (EXIT-CHASE): disabled in tripod Habitat Watch (`camp_xy=True`)!
                            last_snap = self._last_locked_snapshot
                            camp_xy_exit = bool(self._mission.get("camp_xy", False)) and (self._user_locked_id is None)
                            if (
                                (not camp_xy_exit)
                                and mode in ("track_live", "autonomous")
                                and last_snap is not None
                                and last_snap.get("track_id") == self._locked_id
                                and int(last_snap.get("misses", 1)) == 0
                                and float(last_snap.get("focus_score", 0.0)) >= 80.0
                                and float(last_snap.get("speed_um_s", 0.0)) >= 28.0
                                and (now_mono - float(last_snap.get("ts", 0.0))) < 0.9
                                and now_mono >= self._exit_reacquire_until
                            ):
                                lcx, lcy = float(last_snap["cx"]), float(last_snap["cy"])
                                lvx, lvy = float(last_snap["vx"]), float(last_snap["vy"])
                                near_edge = (
                                    lcx <= (140.0 * res_scale)
                                    or lcx >= (w - 140.0 * res_scale)
                                    or lcy <= (110.0 * res_scale)
                                    or lcy >= (h - 110.0 * res_scale)
                                )
                                if near_edge and math.hypot(lvx, lvy) >= 20.0:
                                    v_mag = math.hypot(lvx, lvy)
                                    lead_px = min(w * 0.28, max(160.0 * res_scale, min(v_mag, 550.0) * 0.50))
                                    ex_lead = (lvx / v_mag) * lead_px
                                    ey_lead = (lvy / v_mag) * lead_px
                                    d_slide = mat @ np.array([ex_lead, ey_lead], dtype=np.float64)
                                    mx_now = float(pos_now.get("X") or 0.0)
                                    my_now = float(pos_now.get("Y") or 0.0)
                                    dx_l = self._slide_delta_to_motor_delta(
                                        "X", float(np.clip(d_slide[0], -2.2, 2.2)), mx_now, reverse_thresh=0.16
                                    )
                                    dy_l = self._slide_delta_to_motor_delta(
                                        "Y", float(np.clip(d_slide[1], -2.2, 2.2)), my_now, reverse_thresh=0.16
                                    )
                                    self._exit_reacquire_until = now_mono + 2.0
                                    self._exit_reacquire_hint = {
                                        "ts": now_mono,
                                        "vx": lvx,
                                        "vy": lvy,
                                        "speed_um_s": float(last_snap.get("speed_um_s", 0.0)),
                                    }
                                    self._auto_state = "EXIT-CHASE"
                                    self._log(
                                        "ok",
                                        f"Fast swimmer #{self._locked_id} exited border -> predictive lead step ({dx_l:+.2f}°, {dy_l:+.2f}°)",
                                    )
                                    self.stage.stream_delta_deg(dx_l, dy_l, 0.0, allow_z_channel_clamp=True)
                            self._locked_id = None
                            self._user_locked_id = None
                            self._sluggish_since_mono = 0.0
                            self._last_locked_snapshot = None
                            border_clip_streak = 0
                            self.z_chaser.reset()
                            if camp_xy_exit and self.recorder.is_recording and self.recorder.active_duration_s < 22.0:
                                # Cinema Tripod post-trims exact empty tails with zero penalty, so roll 4.2s
                                # to keep filming organisms through brief occlusions or catch new arrivals!
                                outro_s = 4.2 if (self._zoom_setting in ("auto", "1.0") and w >= 1600) else 0.30
                                self._habitat_outro_until = now_mono + outro_s
                            else:
                                self._habitat_outro_until = 0.0
                                self._finish_auto_recording()
                            if mode == "autonomous":
                                self._last_patrol_step_mono = now_mono
                                self._post_chase_settle_until = now_mono + 1.3
                            locked = None
                    else:
                        # Strict Sticky Ownership + Lightning <=1.5s Proportional World-Displacement Anti-Zombie Guard:
                        # Runs on BOTH clicked and auto-acquired fast swimmers (never paused during FOCUS/ZOOM!) so
                        # static specks NEVER steal 5 seconds of pursuit!
                        ld = locked.to_dict(um_per_px=um_per_px)
                        is_user_pin = (self._user_locked_id is not None and locked.track_id == self._user_locked_id)
                        init_spd_ref = self._user_locked_init_spd_um if is_user_pin else self._locked_init_spd_um
                        acq_age_s = now_mono - (self._user_locked_mono if is_user_pin else self._locked_acq_mono)
                        cur_spd_l = float(ld.get("speed_um_s", 0.0))
                        cur_diam_l = float(ld.get("equiv_diam_um", 0.0))
                        w_disp_px = locked.world_net_disp_window_px(ts, window_s=1.6)
                        w_disp_um = w_disp_px * um_per_px
                        is_hm_z = obj_name in ("40x", "100x")
                        # Static dust moves <1-2 um on 40x (1-6 um on 10x); scale world-displacement floors
                        # cleanly to 40x FOV (0.25 um/px -> 10 um = 40 px!) so real 38-79 um/s turning swimmers
                        # are NEVER dropped as static/zombie targets!
                        min_exp_um = (
                            min(6.0, max(3.5, 0.08 * init_spd_ref * 1.6))
                            if is_hm_z
                            else min(12.0, max(8.0, 0.12 * init_spd_ref * 1.6))
                        )
                        xy_idle_s = now_mono - max(self._axis_last_moving_mono["X"], self._axis_last_moving_mono["Y"])
                        xy_settled_now = (not xy_moving) and (settled_frames_now >= 3)
                        # Direct 1-second pixel-space rigid background check: if mathematically proven stationary
                        # relative to the slide constellation (`is_static_bg`), drop IMMEDIATELY (never film dirt)!
                        camp_xy_here = bool(self._mission.get("camp_xy", False)) and (not is_user_pin)
                        z_quiet_here = (now_mono - max(self._last_z_moving_mono, self._camp_last_z_step_mono)) >= 2.5
                        if cur_spd_l >= (4.5 if is_hm_z else 10.0) or w_disp_um >= (8.5 if is_hm_z else 18.0):
                            self._rec_last_motile_mono = now_mono
                        grazing_pause_ok = (
                            camp_xy_here
                            and (not xy_moving)
                            and z_quiet_here
                            and self.recorder.is_recording
                            and locked.misses == 0
                            and locked.focus_score >= (sharp_track_min * 0.75)
                            and (locked.net_disp_px * um_per_px) >= (12.0 if is_hm_z else 30.0)
                            and (now_mono - self._rec_last_motile_mono) <= 2.4
                        )
                        locked_trav_um = float(getattr(locked, "total_travel_px", 0.0)) * um_per_px
                        locked_net_um = float(getattr(locked, "net_disp_px", 0.0)) * um_per_px
                        locked_jitter_floc = (
                            locked_trav_um >= 100.0
                            and (locked_net_um / max(1.0, locked_trav_um)) < 0.14
                        )
                        proved_motile_habitat = (
                            camp_xy_here
                            and self.recorder.is_recording
                            and z_quiet_here
                            and (not locked_jitter_floc)
                            and (
                                grazing_pause_ok
                                or (w_disp_um >= (9.5 if is_hm_z else 24.0) and (locked.net_disp_px * um_per_px) >= (11.0 if is_hm_z else 26.0))
                            )
                        )
                        proven_static_bg = (
                            bool(getattr(locked, "is_static_bg", False))
                            and (not proved_motile_habitat)
                            and (locked_jitter_floc or w_disp_um < (14.0 if is_hm_z else 32.0))
                        )
                        camp_rec_grace = (
                            camp_xy_here
                            and self.recorder.is_recording
                            and (not proven_static_bg)
                            and locked.misses <= 3
                            and locked.focus_score >= (sharp_track_min * 0.65)
                            and (
                                w_disp_um >= (5.5 if is_hm_z else 12.0)
                                or (locked.net_disp_px * um_per_px) >= (8.0 if is_hm_z else 18.0)
                                or proved_motile_habitat
                            )
                        )
                        rec_alive_grace = camp_rec_grace or (
                            self.recorder.is_recording
                            and (not proven_static_bg)
                            and locked.misses <= 3
                            and locked.focus_score >= (sharp_track_min * 0.85)
                            and (cur_spd_l >= (4.5 if is_hm_z else 10.0) or w_disp_um >= (6.5 if is_hm_z else 14.0))
                        )
                        zombie_fast = (
                            (not rec_alive_grace)
                            and (not camp_rec_grace)
                            and (not (self.recorder.is_recording and w_disp_um >= (10.0 if is_hm_z else 25.0) and locked.focus_score >= (1000.0 if is_hm_z else 2000.0)))
                            and (init_spd_ref >= 25.0)
                            and (acq_age_s >= 1.4)
                            and (
                                (len(locked.world_hist) >= 6 and w_disp_um < min_exp_um)
                                or (xy_idle_s >= 1.4 and w_disp_um < max((6.5 if is_hm_z else 14.0), min_exp_um))
                                or (xy_settled_now and cur_spd_l < (3.0 if is_hm_z else 7.0) and w_disp_um < (11.0 if is_hm_z else 28.0))
                            )
                        )
                        blur_zombie = (
                            (not rec_alive_grace)
                            and (not camp_rec_grace)
                            and (w_disp_um < (12.0 if is_hm_z else 30.0))
                            and (init_spd_ref >= 25.0)
                            and (acq_age_s >= 1.2)
                            and (cur_spd_l < (5.5 if is_hm_z else 14.0))
                            and (locked.focus_score < 600.0)
                        )
                        pulsating_rare_ok = (
                            locked_is_rare
                            and (not bool(getattr(locked, "is_static_bg", False)))
                            and (
                                float(getattr(locked, "area_pulsation_ratio", 0.0)) >= 0.24
                                or float(getattr(locked, "extent_pulsation_ratio", 0.0)) >= 0.24
                            )
                        )
                        is_static_dirt = (not pulsating_rare_ok) and (
                            proven_static_bg
                            or (
                                (not is_user_pin)
                                and (not rec_alive_grace)
                                and (w_disp_um < (11.0 if is_hm_z else 30.0))
                                and (xy_settled_now or xy_idle_s >= 1.3)
                                and ((cur_spd_l < (2.5 if is_hm_z else 6.0)) or (len(locked.world_hist) >= 8 and w_disp_px < 18.0))
                                and (cur_diam_l < (24.0 if is_hm_z else 36.0))
                            )
                            or zombie_fast
                            or blur_zombie
                        )
                        if is_static_dirt and not self._agent_directive.get("hold_current_target"):
                            if self._sluggish_since_mono <= 0.0:
                                self._sluggish_since_mono = now_mono
                            elif (not z_moving or (now_mono - self._sluggish_since_mono) >= 0.9) and (now_mono - self._sluggish_since_mono) >= (0.35 if (zombie_fast or blur_zombie) else 1.0) and mode in ("track_live", "autonomous"):
                                drop_tid = locked.track_id
                                if camp_xy_here and self.recorder.is_recording and self.recorder.active_duration_s < 18.0 and (self._zoom_setting in ("auto", "1.0") and w >= 1600):
                                    # Studio Tripod: roll 4.2s outro instead of slamming the clip shut mid-occlusion!
                                    # Cinema Auto-Director v6.0 cleanly trims any dead tail with zero penalty.
                                    self._habitat_outro_until = max(self._habitat_outro_until, now_mono + 4.2)
                                else:
                                    done_drop = self._finish_auto_recording()
                                    if done_drop and not done_drop.get("discarded"):
                                        recent_recorded_tracks[drop_tid] = now_mono
                                self._log("info", f"Dropped static/zombie target #{locked.track_id} (world_disp={w_disp_um:.1f}um)")
                                # Blacklist dropped static/zombie track for 120s so brightfield contour flicker
                                # never re-locks and re-records the exact same static biofilm clump in a loop!
                                zombie_blacklist[drop_tid] = now_mono + 120.0
                                recent_recorded_tracks[drop_tid] = now_mono
                                self._locked_id = None
                                self._user_locked_id = None
                                self._locked_init_spd_um = 0.0
                                self._sluggish_since_mono = 0.0
                                self.z_chaser.reset()
                                if mode == "autonomous":
                                    self._post_chase_settle_until = now_mono + 1.3
                                locked = None
                        else:
                            self._sluggish_since_mono = 0.0

                # Rare-specimen preemption: if currently locked onto a common small flagellate and a
                # genuinely rare specimen (rotifer / giant ciliate / colonial alga) appears sharply, switch immediately!
                if locked is not None and (not locked_is_rare) and tracks and mode in ("track_dry_run", "track_live", "autonomous"):
                    preempt = self.pick_rare_preemption_candidate(
                        locked,
                        tracks,
                        objective=obj_name,
                        um_per_px=um_per_px,
                        sharp_track_min=sharp_track_min,
                        group_frame_um=group_frame_um,
                        recent_recorded_tracks=recent_recorded_tracks,
                        now_mono=now_mono,
                    )
                    if preempt is not None:
                        rare_cand, rare_why = preempt
                        if self.recorder.is_recording:
                            done_pre = self._finish_auto_recording()
                            if done_pre and not done_pre.get("discarded"):
                                recent_recorded_tracks[locked.track_id] = now_mono
                        rare_cand.pin_lock_appearance()
                        self._locked_id = rare_cand.track_id
                        self._last_rare_preempt_mono = now_mono
                        self._locked_init_spd_um = rare_cand.speed_px_s * um_per_px
                        self._locked_acq_mono = now_mono
                        self._chase_started_mono = now_mono
                        self._sluggish_since_mono = 0.0
                        border_clip_streak = 0
                        rec_soft_streak = 0
                        rec_idle_streak = 0
                        self.z_chaser.reset()
                        locked = rare_cand
                        locked_is_rare = True
                        locked_rare_reason = rare_why
                        self._log(
                            "ok",
                            f"Rare specimen priority switch -> #{rare_cand.track_id} ({rare_cand.taxon_label or rare_why})",
                        )

                z_quiet_s = now_mono - max(self._last_z_moving_mono, self._camp_last_z_step_mono)
                stage_settled_for_acq = (
                    (not xy_moving)
                    and (not z_moving)
                    and (z_quiet_s >= 1.2)
                    and (settled_frames_now >= 5)
                    and ((now_mono - self._last_xy_moving_mono) >= 0.35)
                    and (mode != "autonomous" or now_mono >= self._post_chase_settle_until)
                )
                if locked is None and tracks and stage_settled_for_acq and mode in ("track_dry_run", "track_live", "autonomous"):
                    # Strict settled auto-acquire: ban edge artifacts (110px margin) and require sustained real motion
                    # (with relaxed edge/pulsation admission for genuinely rare specimens like anchored rotifers!)
                    hint = self._exit_reacquire_hint
                    hint_active = hint is not None and (now_mono - float(hint.get("ts", 0.0))) < 2.5
                    min_acq_hits = 4 if hint_active else 6
                    edge_pad = int(round(110.0 * res_scale))
                    rare_edge_pad = int(round(36.0 * res_scale))
                    min_acq_diam_um = (
                        (14.5 if camp_xy_mode else 18.0)
                        if (mode in ("track_live", "autonomous") and obj_name == "10x")
                        else 0.0
                    )
                    cands: list[TrackedMicrobe] = []
                    is_hm_acq = obj_name in ("40x", "100x")
                    for t in tracks:
                        t_giant_flyby = (
                            t.hits >= 3
                            and t.misses == 0
                            and (not getattr(t, "is_static_bg", False))
                            and is_sharp_giant_flyby(t, objective=obj_name, um_per_px=um_per_px)
                        )
                        if t_giant_flyby:
                            if not (
                                t.bbox[0] <= rare_edge_pad or t.bbox[1] <= rare_edge_pad
                                or (t.bbox[0] + t.bbox[2]) >= (w - rare_edge_pad)
                                or (t.bbox[1] + t.bbox[3]) >= (h - rare_edge_pad)
                            ):
                                cands.append(t)
                                continue
                        if t.hits < min_acq_hits or t.misses != 0 or getattr(t, "is_static_bg", False):
                            continue
                        if now_mono < zombie_blacklist.get(t.track_id, 0.0):
                            continue
                        t_diam = 2.0 * math.sqrt(max(1.0, t.area_px) / math.pi) * um_per_px
                        t_spd = t.speed_px_s * um_per_px
                        t_disp = t.net_disp_px * um_per_px
                        t_rare, _t_rare_why = is_rare_specimen(t, objective=obj_name, um_per_px=um_per_px)
                        if t_rare and t.focus_score >= (sharp_track_min * 0.75):
                            if not (
                                t.bbox[0] <= rare_edge_pad or t.bbox[1] <= rare_edge_pad
                                or (t.bbox[0] + t.bbox[2]) >= (w - rare_edge_pad)
                                or (t.bbox[1] + t.bbox[3]) >= (h - rare_edge_pad)
                            ):
                                cands.append(t)
                                continue
                        if t_diam < min_acq_diam_um:
                            continue
                        # Scale physical micron motility gates cleanly for 40x/100x (0.25 um/px -> 10 um = 40 px!)
                        # so grazing 40x ciliates, flagellates, rotifers & Stentor (3-12 um/s, 10-22 um) acquire cleanly!
                        motile_acq = (
                            (t_spd >= (9.0 if is_hm_acq else 20.0) and t_disp >= (12.0 if is_hm_acq else 28.0))
                            or (
                                mode in ("track_live", "autonomous")
                                and t.hits >= 10
                                and t.focus_score >= sharp_track_min
                                and t_spd >= (5.5 if is_hm_acq else 12.0)
                                and t_disp >= (10.0 if is_hm_acq else 24.0)
                            )
                            or (
                                # Large sharp grazing rotifers / paramecia / hypotrichs / amoebae moving steadily
                                mode in ("track_live", "autonomous")
                                and t.hits >= (10 if is_hm_acq else 12)
                                and bool(getattr(t, "rel_disp_valid", False))
                                and t.focus_score >= (sharp_track_min if is_hm_acq else (sharp_track_min * 1.15))
                                and t_diam >= (20.0 if is_hm_acq else 32.0)
                                and t_spd >= (3.0 if is_hm_acq else 6.0)
                                and t_disp >= (
                                    max(9.0, min(22.0, t_diam * 0.45))
                                    if is_hm_acq
                                    else max(24.0, t_diam * 0.90)
                                )
                            )
                        )
                        if not motile_acq:
                            continue
                        min_w_acq_um = 8.5 if is_hm_acq else 20.0
                        if not (len(t.world_hist) < 6 or (t.world_net_disp_window_px(ts, window_s=1.5) * um_per_px) >= min_w_acq_um):
                            continue
                        giant_foc_floor = 650.0 if is_hm_acq else 2200.0
                        if t_diam >= 42.0 and t.focus_score < giant_foc_floor:
                            continue
                        if (
                            t.bbox[0] <= edge_pad or t.bbox[1] <= edge_pad
                            or (t.bbox[0] + t.bbox[2]) >= (w - edge_pad)
                            or (t.bbox[1] + t.bbox[3]) >= (h - edge_pad)
                        ):
                            continue
                        cands.append(t)
                    if cands:
                        # Mission-driven target ranking: honors target_pref, min_size_um, strict 40x Macro Close-Up floor & rare priority!
                        rank_pool = self.filter_macro_candidates(
                            cands,
                            objective=obj_name,
                            um_per_px=um_per_px,
                            sharp_track_min=sharp_track_min,
                            group_frame_um=group_frame_um,
                        )
                        if rank_pool:
                            best = max(
                                rank_pool,
                                key=lambda cand: self.score_lock_candidate(
                                    cand,
                                    cands,
                                    um_per_px=um_per_px,
                                    objective=obj_name,
                                    sharp_track_min=sharp_track_min,
                                    group_frame_um=group_frame_um,
                                    hint=hint,
                                    hint_active=hint_active,
                                ),
                            )
                            best.pin_lock_appearance()
                            self._locked_id = best.track_id
                            self._locked_init_spd_um = best.speed_px_s * um_per_px
                            self._locked_acq_mono = now_mono
                            self._chase_started_mono = now_mono
                            if hint_active:
                                self._exit_reacquire_hint = None
                            locked = best
                            locked_is_rare, locked_rare_reason = is_rare_specimen(
                                best, objective=obj_name, um_per_px=um_per_px
                            )
                            self.z_chaser.reset()
                            rare_tag_msg = f" [RARE:{locked_rare_reason}]" if locked_is_rare else ""
                            self._log("ok", f"Acquired target #{best.track_id} ({best.speed_px_s * um_per_px:.0f} um/s){rare_tag_msg}")

                if locked is not None:
                    self._last_target_seen_mono = now_mono
                    self._post_pump_search_active = False
                    camp_xy_now = bool(self._mission.get("camp_xy", False)) and (self._user_locked_id is None)
                    self._auto_state = "HABITAT-CAMP" if camp_xy_now else "CHASE"
                    # Track the true biological focal plane while locked onto a sharp living swimmer
                    # (bounded within +-3.5 deg of initial anchor so a Z-chase excursion NEVER drags patrol off-plane!)
                    if locked.misses == 0 and locked.focus_score >= sharp_track_min and (not z_moving):
                        z_cur_p = pos_now.get("Z")
                        if z_cur_p is not None:
                            if self._patrol_anchor_z is None or abs(float(z_cur_p) - self._patrol_anchor_z) <= 3.5:
                                self._patrol_anchor_z = float(z_cur_p)
                        self._patrol_blur_streak = 0
                    # Only refresh exit-chase snapshot on genuine in-frame hits (never overwrite with missed coast!)
                    if locked.misses == 0 and locked.focus_score >= 25.0:
                        self._last_locked_snapshot = {
                            "track_id": locked.track_id,
                            "cx": locked.cx,
                            "cy": locked.cy,
                            "vx": locked.vx_px_s,
                            "vy": locked.vy_px_s,
                            "speed_um_s": locked.speed_px_s * um_per_px,
                            "focus_score": locked.focus_score,
                            "misses": 0,
                            "ts": now_mono,
                        }

                    # Check max chase duration (unless AI agent requested hold)
                    # Extend max chase duration (+15s) automatically when multiple microbes are interacting in focus!
                    live_sharp_peers = sum(
                        1 for t in tracks
                        if t.hits >= 4 and t.misses == 0 and t.focus_score >= sharp_track_min
                        and ((t.speed_px_s * um_per_px) >= 5.0 or (t.net_disp_px * um_per_px) >= 10.0)
                    )
                    eff_max_chase = self._max_chase_s + (15.0 if live_sharp_peers >= 2 else 0.0) + (25.0 if locked_is_rare else 0.0)
                    if (
                        mode == "autonomous"
                        and not self._agent_directive.get("hold_current_target")
                        and (now_mono - self._chase_started_mono) > eff_max_chase
                    ):
                        self._locked_id = None
                        self._finish_auto_recording()
                        self._log("info", f"Max chase duration ({eff_max_chase:.0f}s) reached — resuming patrol")
                        locked = None

                # Compute real-time multi-microbe & complex-interaction scene telemetry
                # STRICT stage-compensated WORLD-SPACE motility gate: every track counted toward multi-microbe
                # or interaction telemetry MUST independently prove sustained world-space locomotion
                # (world_disp >= 22 um, speed >= 11 um/s, diam >= 13 um) so static detritus/orbs NEVER spoof
                # 4x/6x_in_focus during stage pans!
                # Also detect dark meniscus/bubble void walls (>14% deep shadow below darkfield water floor).
                g_void = cv2.cvtColor(cv2.resize(bgr, (80, 45), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                p50_void = float(np.median(g_void))
                dark_void_meniscus = (p50_void >= 65.0) and (float(np.mean(g_void < (p50_void - 45.0))) >= 0.14)
                if dark_void_meniscus and not metrics.get("suppressed"):
                    metrics["suppressed"] = "MENISCUS"
                sup_raw_str = str(metrics.get("suppressed") or "")
                is_suppressed = bool(sup_raw_str) and (sup_raw_str != "XY-CHASE")
                is_chasing_now = (sup_raw_str == "XY-CHASE")
                is_hm_live = obj_name in ("40x", "100x")
                min_vis_area = 95.0 if obj_name == "4x" else 110.0
                min_multi_diam = 12.5 if obj_name == "10x" else 6.5
                ml_min_disp = 11.0 if is_hm_live else 28.0
                ml_min_wdisp = 8.5 if is_hm_live else 22.0
                ml_min_spd = 4.5 if is_hm_live else 11.0
                ml_rel_px_floor = 12.0 * res_scale if is_hm_live else 20.0 * res_scale
                ml_rel_diam_frac = 0.35 if is_hm_live else 0.80
                motile_live = [
                    t for t in tracks
                    if t.hits >= (10 if is_hm_live else 12)
                    and t.misses == 0
                    and bool(getattr(t, "rel_disp_valid", False))
                    and (not getattr(t, "is_static_bg", False))
                    and t.area_px >= min_vis_area
                    and (2.0 * math.sqrt(max(1.0, t.area_px) / math.pi) * um_per_px) >= min_multi_diam
                    and (t.net_disp_px * um_per_px) >= ml_min_disp
                    and (len(t.world_hist) >= 6 and (t.world_net_disp_window_px(ts, window_s=2.0) * um_per_px) >= ml_min_wdisp)
                    and (getattr(t, "rel_disp_1s_px", 0.0) >= max(ml_rel_px_floor, ml_rel_diam_frac * (2.0 * math.sqrt(max(1.0, t.area_px) / math.pi))))
                    and (t.speed_px_s * um_per_px) >= ml_min_spd
                ]
                sharp_live_tracks = [
                    t for t in motile_live
                    if t.focus_score >= sharp_track_min
                    and not (
                        t.bbox[0] <= 40 or t.bbox[1] <= 32
                        or (t.bbox[0] + t.bbox[2]) >= (w - 40)
                        or (t.bbox[1] + t.bbox[3]) >= (h - 32)
                    )
                ]
                close_encounter = False
                group_peers: list[TrackedMicrobe] = []
                peer_sharp_min = sharp_track_min * 0.90
                for ia in range(len(sharp_live_tracks)):
                    ta = sharp_live_tracks[ia]
                    ta_inner = (35.0 <= ta.cx <= (w - 35.0)) and (35.0 <= ta.cy <= (h - 35.0))
                    for ib in range(ia + 1, len(sharp_live_tracks)):
                        tb = sharp_live_tracks[ib]
                        tb_inner = (35.0 <= tb.cx <= (w - 35.0)) and (35.0 <= tb.cy <= (h - 35.0))
                        d_um = math.hypot(ta.cx - tb.cx, ta.cy - tb.cy) * um_per_px
                        if ta_inner and tb_inner and d_um <= close_enc_um:
                            close_encounter = True
                        if locked is not None and (ta.track_id == locked.track_id or tb.track_id == locked.track_id):
                            other = tb if ta.track_id == locked.track_id else ta
                            if other.focus_score >= peer_sharp_min and d_um <= group_frame_um:
                                group_peers.append(other)

                turning_event = False
                for tr in sharp_live_tracks:
                    if (tr.speed_px_s * um_per_px) >= 15.0 and (tr.total_travel_px * um_per_px) >= 45.0:
                        hdg = math.atan2(tr.vy_px_s, tr.vx_px_s)
                        prev_h = prev_headings.get(tr.track_id)
                        if prev_h is not None:
                            d_ang = abs((hdg - prev_h[0] + math.pi) % (2.0 * math.pi) - math.pi)
                            if d_ang >= math.radians(52.0) and (now_mono - prev_h[1]) >= 1.5:
                                turning_event = True
                                prev_headings[tr.track_id] = (hdg, now_mono)
                            elif (now_mono - prev_h[1]) >= 0.40:
                                prev_headings[tr.track_id] = (hdg, prev_h[1])
                        else:
                            prev_headings[tr.track_id] = (hdg, now_mono - 1.5)

                # Real-time Area-of-Interest (AOI debris/activity habitat) & Dramatic Large-Arrival detector
                camp_xy_mode = bool(self._mission.get("camp_xy", False)) and (self._user_locked_id is None)
                aoi_now = self._score_area_of_interest(bgr, motile_live, sharp_live_tracks, um_per_px, sup_raw_str)
                self._aoi_info = aoi_now
                dramatic_now = self._update_dramatic_scene_change(
                    bgr=bgr,
                    settled_frames=settled_frames_now,
                    xy_moving=xy_moving,
                    z_moving=z_moving,
                    suppressed=sup_raw_str,
                    um_per_px=um_per_px,
                )
                self._dramatic_event = dramatic_now
                if dramatic_now.get("active") or len(sharp_live_tracks) >= 1:
                    self._camp_last_activity_mono = now_mono
                if dramatic_now.get("active") or len(sharp_live_tracks) >= 1 or len(motile_live) >= 1:
                    self._camp_last_mover_mono = now_mono
                scene_info = {
                    "sharp_microbe_count": len(sharp_live_tracks),
                    "close_encounter": close_encounter,
                    "turning_event": turning_event,
                    "dramatic_arrival": bool(dramatic_now.get("active", False)),
                    "scene_change_pct": float(dramatic_now.get("changed_pct", 0.0)),
                    "habitat_camp": bool(camp_xy_mode and (aoi_now.get("is_rich") or len(sharp_live_tracks) >= 1)),
                }

                # Strict Documentary Clip Gate: NEVER open a clip on static dust, tiny phantoms,
                # border-clipped organisms, suppressed focus sweeps, frosted diffuser, or blurry ghosts!
                locked_is_giant_flyby = (
                    locked is not None
                    and is_sharp_giant_flyby(locked, objective=obj_name, um_per_px=um_per_px)
                )
                if auto_record and locked is not None and locked.hits >= (3 if locked_is_giant_flyby else 5):
                    t_dict = locked.to_dict(um_per_px=um_per_px)
                    bx, by, bw, bh = locked.bbox
                    # Check framing against the ACTUAL recorded clip crop viewport (not just raw 1080p edges!)
                    # so zoomed 1.5x/2.0x clips NEVER keep rolling when the organism swims outside the crop!
                    if self.recorder.is_recording and self._clip_locked_zoom > 1.02:
                        rz = float(self._clip_locked_zoom)
                        rcw = max(160.0, w / rz)
                        rch = max(90.0, h / rz)
                        rx0 = max(0.0, min(w - rcw, self._clip_locked_cx * w - rcw * 0.5))
                        ry0 = max(0.0, min(h - rch, self._clip_locked_cy * h - rch * 0.5))
                        rx1, ry1 = rx0 + rcw, ry0 + rch
                        pad_b = 20.0
                        is_border_clipped = (bx <= rx0 + pad_b) or (by <= ry0 + pad_b) or ((bx + bw) >= rx1 - pad_b) or ((by + bh) >= ry1 - pad_b)
                    else:
                        is_border_clipped = (bx <= 24) or (by <= 20) or ((bx + bw) >= (w - 24)) or ((by + bh) >= (h - 20))
                    is_well_framed = (
                        (not is_border_clipped)
                        if locked_is_giant_flyby
                        else ((bx >= 55) and (by >= 40) and ((bx + bw) <= (w - 55)) and ((by + bh) <= (h - 40)))
                    )
                    t_dict["border_clipped"] = is_border_clipped
                    t_dict["suppressed"] = is_suppressed
                    t_dict["chasing"] = is_chasing_now
                    t_dict["err_px"] = round(math.hypot(locked.cx - cx0, locked.cy - cy0), 1)
                    t_dict["frame_w"] = w
                    t_dict["stage_shift_px"] = metrics.get("stage_shift_px") or [0.0, 0.0]
                    # On a parked tripod Habitat Camp, an organism that ALREADY moved >=26um net and pauses (<=4.5s)
                    # to feed on a debris floc is genuine grazing behavior — NOT a stage-pan static debris hijack!
                    # HOWEVER, NEVER apply this override within 2.5s of ANY Z move or Habitat Z-step!
                    # Require quiet Z before starting a recording: 2.5s on tripod Habitat Camp (clean 2.2s pre-roll),
                    # and 0.65s on active Smooth Follow (`macro_40x` / `cinema_follow`) so fast 10x-class swimmers
                    # acquired right after Quick Focus begin recording immediately (pre-roll is still clamped by stage_quiet_s!).
                    z_quiet_req = (
                        0.35
                        if (locked_is_giant_flyby and (not xy_moving) and (not z_moving))
                        else (2.5 if camp_xy_mode else 0.65)
                    )
                    z_step_quiet = (now_mono - max(float(getattr(self, "_last_z_moving_mono", 0.0)), float(getattr(self, "_camp_last_z_step_mono", 0.0)))) >= z_quiet_req
                    gp_disp_min = 11.0 if is_hm_live else 26.0
                    gp_wdisp_min = 8.5 if is_hm_live else 22.0
                    gp_rec_disp_min = 13.0 if is_hm_live else 30.0
                    locked_trav_clip = float(getattr(locked, "total_travel_px", 0.0)) * um_per_px
                    locked_net_clip = float(getattr(locked, "net_disp_px", 0.0)) * um_per_px
                    locked_jitter_clip = (
                        locked_trav_clip >= 100.0
                        and (locked_net_clip / max(1.0, locked_trav_clip)) < 0.14
                    )
                    if camp_xy_mode and (not xy_moving) and z_step_quiet and (not locked_jitter_clip) and (
                        (
                            float(t_dict.get("net_disp_um", 0.0)) >= gp_disp_min
                            and (locked.world_net_disp_window_px(ts, window_s=2.0) * um_per_px) >= gp_wdisp_min
                        )
                        or (
                            self.recorder.is_recording
                            and float(t_dict.get("net_disp_um", 0.0)) >= gp_rec_disp_min
                            and (now_mono - self._rec_last_motile_mono) <= (8.0 if float(t_dict.get("net_disp_um", 0.0)) >= (25.0 if is_hm_live else 55.0) else 4.5)
                        )
                    ):
                        t_dict["is_static_bg"] = False

                    if self.recorder.is_recording:
                        if is_border_clipped:
                            border_clip_streak += 1
                        else:
                            border_clip_streak = 0
                        if locked.misses > 0 or locked.focus_score < (sharp_track_min * 0.55):
                            rec_soft_streak += 1
                        else:
                            rec_soft_streak = 0
                        if (locked.speed_px_s * um_per_px) < 2.2 and len(sharp_live_tracks) < 2:
                            rec_idle_streak += 1
                        else:
                            rec_idle_streak = 0
                        # Cinema Tripod v6.0, Cinema Smooth Follow, and Rare-Specimen Follow budgets:
                        # Genuinely rare specimens get 28.0 s max duration and +1.8 s extra idle/border/soft patience!
                        if locked_is_rare and not self.recorder.is_rare_recording:
                            self.recorder.promote_to_rare(reason=locked_rare_reason)
                            self._active_clip_rare = True
                            self._active_clip_rare_reason = locked_rare_reason
                        is_cinema_tripod_rec = bool(camp_xy_mode and self._zoom_setting in ("auto", "1.0") and w >= 1600)
                        is_cinema_follow_rec = bool((not camp_xy_mode) and str(self._mission.get("preset") or "") in ("cinema_follow", "macro_40x"))
                        is_rare_rec_now = bool(locked_is_rare or self._active_clip_rare or self.recorder.is_rare_recording)
                        rec_budget = self.get_recording_budget(
                            is_rare=is_rare_rec_now,
                            is_cinema_tripod=is_cinema_tripod_rec,
                            is_cinema_follow=is_cinema_follow_rec,
                        )
                        max_clip_dur_s = max(float(rec_budget["max_duration_s"]), float(self.recorder.max_duration_s))
                        soft_limit_f = int(rec_budget["soft_limit_f"])
                        soft_min_s = float(rec_budget["soft_min_s"])
                        border_limit_f = int(rec_budget["border_limit_f"])
                        idle_limit_f = int(rec_budget["idle_limit_f"])
                        idle_min_s = float(rec_budget["idle_min_s"])
                        soft_tail_cut = (rec_soft_streak >= soft_limit_f) and (self.recorder.active_duration_s >= soft_min_s)
                        idle_tail_cut = (rec_idle_streak >= idle_limit_f) and (self.recorder.active_duration_s >= idle_min_s)
                        if border_clip_streak >= border_limit_f or soft_tail_cut or idle_tail_cut or self.recorder.active_duration_s >= max_clip_dur_s:
                            relay_peer = None
                            if (border_clip_streak >= 6 or soft_tail_cut or idle_tail_cut) and self.recorder.active_duration_s < max_clip_dur_s:
                                is_hm_relay = obj_name in ("40x", "100x")
                                min_r_spd = 7.0 if is_hm_relay else 12.0
                                min_r_disp = 12.0 if is_hm_relay else 28.0
                                min_r_hits = 8 if is_hm_relay else 12
                                relay_pool = sharp_live_tracks if sharp_live_tracks else (motile_live if is_cinema_tripod_rec else [])
                                relay_peer = next(
                                    (
                                        t for t in relay_pool
                                        if t.track_id != locked.track_id
                                        and t.hits >= min_r_hits
                                        and (t.speed_px_s * um_per_px) >= min_r_spd
                                        and (t.net_disp_px * um_per_px) >= min_r_disp
                                    ),
                                    None,
                                )
                            if relay_peer is not None:
                                border_clip_streak = 0
                                rec_soft_streak = 0
                                rec_idle_streak = 0
                                self._locked_id = relay_peer.track_id
                                locked = relay_peer
                                self._log("ok", f"Relay handoff -> #{relay_peer.track_id}")
                            else:
                                border_clip_streak = 0
                                rec_soft_streak = 0
                                rec_idle_streak = 0
                                rec_tid = locked.track_id
                                done = self._finish_auto_recording()
                                if done and (not done.get("discarded") or "static" in str(done.get("reason", ""))):
                                    recent_recorded_tracks[rec_tid] = now_mono
                                self._locked_id = None
                                if mode == "autonomous":
                                    self._last_patrol_step_mono = now_mono
                                locked = None
                        else:
                            self.recorder.write_frame(
                                bgr,
                                t_dict,
                                self.stage.get_positions_snapshot(),
                                scene_dict=scene_info,
                            )
                    else:
                        if is_border_clipped:
                            border_clip_streak += 1
                            if border_clip_streak >= 25:
                                # Release non-recording lock pinned on border so we pick an in-frame swimmer!
                                border_clip_streak = 0
                                self._locked_id = None
                                if mode == "autonomous":
                                    self._last_patrol_step_mono = now_mono
                                locked = None
                        else:
                            border_clip_streak = 0
                        if locked is None:
                            continue
                        # Prevent duplicate fragmented clips of the exact same organism within 15s!
                        on_cooldown = (now_mono - recent_recorded_tracks.get(locked.track_id, -1e9)) < 15.0
                        spd_um = float(t_dict.get("speed_um_s", 0.0))
                        disp_um = float(t_dict.get("net_disp_um", 0.0))
                        trav_um = float(t_dict.get("total_travel_um", 0.0))
                        diam_um = float(t_dict.get("equiv_diam_um", 0.0))
                        foc_now = float(t_dict.get("focus_score", 0.0))
                        # Under -7 EV darkfield, real sharp swimmers & colonial protists (e.g. 81/100 HERO tandem
                        # at 14.6um, striated flagellates at 18-19um) report bright-core diameters of 14-21um;
                        # Cinema Auto-Director v6.0 verifies true pixel scale in post, so allow >=15.5um solo / >=13um multi on tripod!
                        strict_macro_40x = bool(
                            is_hm_live
                            and (
                                str(self._mission.get("preset") or "") == "macro_40x"
                                or float(self._mission.get("min_size_um", 10.0)) >= 10.5
                            )
                        )
                        if obj_name == "10x":
                            if camp_xy_mode:
                                min_clip_diam = 14.5 if len(sharp_live_tracks) >= 2 else 14.8
                            elif str(self._mission.get("preset") or "") == "cinema_follow":
                                min_clip_diam = 16.5
                            else:
                                min_clip_diam = 18.0 if len(sharp_live_tracks) >= 2 else 22.0
                        elif strict_macro_40x:
                            m_sz_req = float(self._mission.get("min_size_um", 10.5))
                            min_clip_diam = max(min_diam_um, 8.5 if (locked_is_rare or len(sharp_live_tracks) >= 3) else m_sz_req)
                        else:
                            min_clip_diam = min_diam_um
                        w_disp_clip_um = (
                            locked.world_net_disp_window_px(ts, window_s=2.0) * um_per_px
                            if len(locked.world_hist) >= 6
                            else disp_um
                        )
                        min_vis_area_eff = (
                            max(min_vis_area, 450.0 if (locked_is_rare or len(sharp_live_tracks) >= 3) else 900.0)
                            if strict_macro_40x
                            else min_vis_area
                        )
                        not_tiny_phantom = (
                            (locked.area_px >= min_vis_area_eff)
                            and (diam_um >= min_clip_diam)
                        )
                        if is_hm_live:
                            # At 40x (0.25 um/px, 320x180 um FOV), 10 um = 40 px! Scale displacement gates
                            # cleanly to high-mag FOV so orbiting ciliates & slow-grazing giant rotifers/Stentor
                            # trigger full native 1080p recording without needing 180-230 px (> screen height!) travel.
                            min_body_start_um = max(9.5, min(24.0, diam_um * 0.65))
                            min_w_disp_um = 6.5 if diam_um >= 20.0 else max(7.0, min_body_start_um * 0.65)
                        else:
                            min_body_start_um = max(20.0, min(58.0, diam_um * 1.15))
                            # Slow-gliding giants (>=30um rotifers, Gonium, Frontonia, grazing ciliates) move
                            # 6-18 um/s — requiring 40-58um in a 2.0s window previously blocked EVERY slow giant!
                            min_w_disp_um = 12.0 if diam_um >= 30.0 else max(14.0, min_body_start_um * 0.70)
                        rare_puls_start = (
                            locked_is_rare
                            and (not getattr(locked, "is_static_bg", False))
                            and (
                                float(getattr(locked, "area_pulsation_ratio", 0.0)) >= 0.24
                                or float(getattr(locked, "extent_pulsation_ratio", 0.0)) >= 0.24
                            )
                        )
                        if is_hm_live:
                            min_macro_spd = 7.5 if strict_macro_40x else 4.5
                            min_giant_spd = 3.8 if strict_macro_40x else 2.8
                            is_motile = locked_is_giant_flyby or rare_puls_start or (
                                bool(getattr(locked, "rel_disp_valid", False))
                                and (not getattr(locked, "is_static_bg", False))
                                and w_disp_clip_um >= min_w_disp_um
                                and (
                                    (disp_um >= min_body_start_um and spd_um >= min_macro_spd and (spd_um >= (min_macro_spd + 1.5) or trav_um >= 14.0))
                                    or (diam_um >= 20.0 and disp_um >= max(9.5, min(22.0, diam_um * 0.50)) and spd_um >= min_giant_spd and trav_um >= 13.0)
                                    or (len(sharp_live_tracks) >= (3 if strict_macro_40x else 2) and disp_um >= min_body_start_um and spd_um >= 4.0)
                                )
                            )
                        else:
                            is_motile = locked_is_giant_flyby or rare_puls_start or (
                                bool(getattr(locked, "rel_disp_valid", False))
                                and (not getattr(locked, "is_static_bg", False))
                                and w_disp_clip_um >= min_w_disp_um
                                and (
                                    (disp_um >= min_body_start_um and spd_um >= 8.0 and (spd_um >= 10.0 or trav_um >= 28.0))
                                    or (diam_um >= 30.0 and disp_um >= max(24.0, min(54.0, diam_um * 0.95)) and spd_um >= 5.0 and trav_um >= 26.0)
                                    or (len(sharp_live_tracks) >= 2 and disp_um >= max(20.0, min(58.0, diam_um * 1.15)) and spd_um >= 8.0)
                                )
                            )
                        # Objective-calibrated foreground sharpness start gate!
                        # Require z_step_quiet (>= 2.5s since last Z-step) so the 2.0s pre-roll NEVER
                        # captures a Z-parallax frame jump!
                        # In Group Action + Studio Tripod mode (`preset == "group_action"` & `camp_xy_mode`),
                        # prioritize multi-organism & close-interaction events (2+ live movers or >=38um macro arrival)
                        # instead of filling clip cooldowns on lone tiny specks!
                        is_sharp = foc_now >= (clip_start_multi if (len(sharp_live_tracks) >= 2 or locked_is_rare) else clip_start_solo)
                        group_tripod_ok = True
                        if camp_xy_mode and str(self._mission.get("preset") or "") == "group_action":
                            group_tripod_ok = bool(
                                locked_is_rare
                                or len(sharp_live_tracks) >= 2
                                or close_encounter
                                or (len(motile_live) >= 2 and is_sharp)
                                or diam_um >= 14.8
                            )
                        cur_xy_pos = self.stage.get_positions_snapshot()
                        is_redundant_now = (
                            cur_xy_pos.get("X") is not None
                            and cur_xy_pos.get("Y") is not None
                            and self.is_redundant_spot_capture(
                                float(cur_xy_pos["X"]),
                                float(cur_xy_pos["Y"]),
                                locked.taxon_label,
                                float(diam_um),
                                is_rare=bool(locked_is_rare or locked_is_giant_flyby),
                                org_count=len(sharp_live_tracks),
                                now_mono=now_mono,
                            )
                        )
                        if is_redundant_now and mode == "autonomous":
                            self._last_patrol_step_mono = min(self._last_patrol_step_mono, now_mono - 30.0)
                        if not (
                            not safety_paused_now
                            and not on_cooldown
                            and not is_redundant_now
                            and z_step_quiet
                            and locked.misses == 0
                            and not is_suppressed
                            and not is_border_clipped
                            and is_well_framed
                            and not_tiny_phantom
                            and is_motile
                            and is_sharp
                            and group_tripod_ok
                        ) and (spd_um >= 8.0 or disp_um >= 14.0):
                            reasons_b = []
                            if safety_paused_now: reasons_b.append("safety_pause")
                            if on_cooldown: reasons_b.append("cooldown")
                            if is_redundant_now: reasons_b.append("redundant_spot_taxon")
                            if not z_step_quiet: reasons_b.append("z_step_quiet")
                            if locked.misses != 0: reasons_b.append(f"misses={locked.misses}")
                            if is_suppressed: reasons_b.append("suppressed")
                            if is_border_clipped: reasons_b.append("border_clipped")
                            if not is_well_framed: reasons_b.append("not_well_framed")
                            if not not_tiny_phantom: reasons_b.append(f"small(d={diam_um:.1f}<{min_clip_diam})")
                            if not is_motile: reasons_b.append(f"not_motile(d={disp_um:.1f},w={w_disp_clip_um:.1f},v={spd_um:.1f},rel={getattr(locked, 'rel_disp_valid', False)})")
                            if not is_sharp: reasons_b.append(f"soft(F={foc_now:.0f}<{clip_start_solo:.0f})")
                            if not group_tripod_ok: reasons_b.append(f"group_gate(d={diam_um:.1f})")
                            self._last_record_block = {
                                "track_id": locked.track_id,
                                "ts": datetime.now().strftime("%H:%M:%S"),
                                "reasons": reasons_b,
                            }
                        if (
                            not safety_paused_now
                            and not on_cooldown
                            and not is_redundant_now
                            and z_step_quiet
                            and locked.misses == 0
                            and not is_suppressed
                            and not is_border_clipped
                            and is_well_framed
                            and not_tiny_phantom
                            and is_motile
                            and is_sharp
                            and group_tripod_ok
                        ):
                            try:
                                # 2.2s pre-roll on Cinema Tripod captures 100% of the organism's entrance from frame 0
                                # (cinema_polish_tripod_clip automatically trims any empty leading frames with 0 penalty!);
                                # 1.4s on direct chase clips.
                                rare_will_xy_follow = bool(
                                    locked_is_rare
                                    and locked_rare_reason != "pulsating_telescoping"
                                    and (mode == "autonomous" or (not camp_xy_mode) or self._rare_follow_override)
                                    and (
                                        obj_name not in ("40x", "100x")
                                        or (spd_um >= 10.0 and float(t_dict.get("net_disp_um", 0.0)) >= 18.0)
                                    )
                                )
                                use_cinema_tripod = bool(
                                    camp_xy_mode
                                    and (not rare_will_xy_follow)
                                    and self._zoom_setting in ("auto", "1.0")
                                    and w >= 1600
                                )
                                is_cinema_follow = bool(
                                    rare_will_xy_follow
                                    or ((not camp_xy_mode) and str(self._mission.get("preset") or "") in ("cinema_follow", "macro_40x"))
                                )
                                start_rare = bool(locked_is_rare or locked_is_giant_flyby)
                                start_rare_why = (
                                    locked_rare_reason
                                    if locked_is_rare
                                    else ("sharp_giant_flyby" if locked_is_giant_flyby else "")
                                )
                                start_budget = self.get_recording_budget(
                                    is_rare=start_rare,
                                    is_cinema_tripod=use_cinema_tripod,
                                    is_cinema_follow=is_cinema_follow,
                                )
                                base_pre = 2.2 if use_cinema_tripod else 1.4
                                # Cap pre-roll strictly to settled motionless time so stage pans or Z-sweeps
                                # that ended <2.5s ago NEVER leak rigid background jumps into frame 0 of a clip!
                                stage_quiet_s = min(
                                    now_mono - max(self._axis_last_moving_mono["X"], self._axis_last_moving_mono["Y"]),
                                    now_mono - max(self._last_z_moving_mono, self._camp_last_z_step_mono),
                                )
                                pre_sec = max(0.0, min(base_pre, stage_quiet_s - 0.35))
                                preroll_bgr = (
                                    self.camera.get_preroll_frames(max_seconds=pre_sec)
                                    if (pre_sec >= 0.15 and hasattr(self.camera, "get_preroll_frames"))
                                    else None
                                )
                                preroll_jpg = (
                                    None
                                    if (preroll_bgr or pre_sec < 0.15)
                                    else self.camera.get_preroll_jpegs(max_seconds=pre_sec)
                                )
                                # Studio Tripod Cinema Auto-Director (1080p full-FOV capture -> post-capture active-span
                                # auto-trim + optimal 1.45x-2.35x subject-centered HD WebM reframing!):
                                # Capturing full 1920x1080 eliminates premature zoomed border-clipping (2x-4x longer
                                # unobstructed organism transit!) and guarantees 0% empty intro/tail & dead-center framing!
                                if use_cinema_tripod or is_cinema_follow or (start_rare and w >= 1600):
                                    # Lock 1.0x full native 1080p on Cinema Tripod, Cinema Smooth Follow, and Rare Follows:
                                    # zero jarring zoom-pumping & maximum border headroom for 7-24s following shots!
                                    self._clip_locked_zoom = 1.0
                                    self._clip_locked_cx = 0.5
                                    self._clip_locked_cy = 0.5
                                elif self._zoom_setting == "auto":
                                    if diam_um >= 48.0 or spd_um >= 145.0:
                                        self._clip_locked_zoom = 1.25
                                    elif diam_um < 28.0 and spd_um < 70.0:
                                        self._clip_locked_zoom = 2.00
                                    else:
                                        self._clip_locked_zoom = 1.50
                                    self._clip_locked_cx = 0.5
                                    self._clip_locked_cy = 0.5
                                else:
                                    try:
                                        self._clip_locked_zoom = float(np.clip(float(self._zoom_setting), 1.0, 2.5))
                                    except Exception:
                                        self._clip_locked_zoom = 1.0
                                    if camp_xy_mode and self._clip_locked_zoom > 1.02:
                                        lead_cx = locked.cx + float(np.clip(locked.vx_px_s * 0.65, -w * 0.16, w * 0.16))
                                        lead_cy = locked.cy + float(np.clip(locked.vy_px_s * 0.65, -h * 0.16, h * 0.16))
                                        self._clip_locked_cx = float(np.clip(lead_cx / max(1.0, float(w)), 0.15, 0.85))
                                        self._clip_locked_cy = float(np.clip(lead_cy / max(1.0, float(h)), 0.15, 0.85))
                                    else:
                                        self._clip_locked_cx = 0.5
                                        self._clip_locked_cy = 0.5
                                # Bind clip-immutable (zoom, cx, cy, look_mode) so overlapping async finalizers NEVER race!
                                clip_z = float(self._clip_locked_zoom)
                                clip_cx = float(self._clip_locked_cx)
                                clip_cy = float(self._clip_locked_cy)
                                clip_look = self._look_mode if self._contrast_enhance else "raw"
                                clip_still_fn = lambda img, _lk=clip_look: self._enhance_clip_still_bgr(img, fixed_look=_lk)
                                # CRITICAL: enhance at FULL NATIVE 1920x1080 (clip_still_fn) for Cinema Tripod,
                                # Cinema Follow, and Rare-Specimen Follow so we NEVER downscale to 720p and upscale back to 1080p!
                                if use_cinema_tripod or ((is_cinema_follow or start_rare) and clip_z <= 1.02 and w >= 1600):
                                    clip_enh_fn = clip_still_fn
                                else:
                                    clip_enh_fn = lambda img, _z=clip_z, _cx=clip_cx, _cy=clip_cy, _lk=clip_look: self._render_clip_frame_bgr(
                                        img, fixed_zoom=_z, fixed_look=_lk, fixed_cx=_cx, fixed_cy=_cy
                                    )
                                # Fixed honest 20.0 FPS CFR matches drift-free phase accumulator for exact 1.00x playback!
                                rec_fps = 20.0
                                rec_soft_streak = 0
                                rec_idle_streak = 0
                                enc_id = self.recorder.start(
                                    frame_shape=(h, w),
                                    fps=rec_fps,
                                    objective=obj_name,
                                    track_id=locked.track_id,
                                    preroll_jpegs=preroll_jpg,
                                    preroll_frames=preroll_bgr,
                                    sharp_frame_thresh=sharp_track_min,
                                    enhance_fn=clip_enh_fn,
                                    enhance_still_fn=clip_still_fn,
                                    max_encode_fps=20.0,
                                    cinema_tripod_1080p=use_cinema_tripod,
                                    is_rare=start_rare,
                                    rare_reason=start_rare_why,
                                    max_duration_s=float(start_budget["max_duration_s"]),
                                    idle_grace_s=float(start_budget["idle_grace_s"]),
                                )
                                self._active_clip_taxon = (locked.taxon_label, locked.taxon_confidence)
                                self._active_clip_rare = bool(start_rare)
                                self._active_clip_rare_reason = str(start_rare_why or "")
                                multi_note = f" [{len(sharp_live_tracks)}x IN FOCUS!]" if len(sharp_live_tracks) >= 2 else ""
                                tx_note = f" [{locked.taxon_label}]" if locked.taxon_label else ""
                                rare_rec_note = f" [RARE:{start_rare_why} max={start_budget['max_duration_s']:.0f}s]" if start_rare else ""
                                self._log("ok", f"Recording sharp encounter {enc_id}{tx_note}{rare_rec_note} (F:{foc_now:.0f}, V:{spd_um:.0f}um/s){multi_note}")
                                self.recorder.write_frame(
                                    bgr,
                                    t_dict,
                                    self.stage.get_positions_snapshot(),
                                    scene_dict=scene_info,
                                )
                            except Exception as exc:
                                self._log("error", f"Recorder start failed: {exc}")
                elif auto_record and (not is_suppressed) and (dramatic_now.get("active") or self._dramatic_rec_active):
                    # Dramatic Large-Organism Arrival / Major Scene-Change Recording (even without a small solo lock!)
                    dbbox = dramatic_now.get("bbox") or [int(w * 0.25), int(h * 0.25), int(w * 0.5), int(h * 0.5)]
                    dbx, dby, dbw, dbh = [int(v) for v in dbbox]
                    d_diam = 2.0 * math.sqrt(max(1.0, float(dbw * dbh) * 0.65) / math.pi) * um_per_px
                    d_foc = float(dramatic_now.get("sharpness", 0.0))
                    d_track_dict = {
                        "track_id": 0,
                        "bbox": [dbx, dby, dbw, dbh],
                        "cx": float(dbx + dbw * 0.5),
                        "cy": float(dby + dbh * 0.5),
                        "focus_score": max(d_foc, sharp_track_min * 0.85 if dramatic_now.get("active") else 0.0),
                        "speed_um_s": 25.0 if dramatic_now.get("active") else 0.0,
                        "equiv_diam_um": round(d_diam, 1),
                        "net_disp_um": 45.0 if dramatic_now.get("active") else 0.0,
                        "total_travel_um": 60.0 if dramatic_now.get("active") else 0.0,
                        "misses": 0,
                        "suppressed": False,
                        "border_clipped": False,
                        "is_static_bg": False,
                        "err_px": round(math.hypot(dbx + dbw * 0.5 - cx0, dby + dbh * 0.5 - cy0), 1),
                        "frame_w": w,
                        "stage_shift_px": metrics.get("stage_shift_px") or [0.0, 0.0],
                    }
                    if self.recorder.is_recording and self._dramatic_rec_active:
                        if dramatic_now.get("active"):
                            self._dramatic_quiet_since = 0.0
                        elif self._dramatic_quiet_since <= 0.0:
                            self._dramatic_quiet_since = now_mono
                        if self.recorder.active_duration_s >= 16.0 or (self._dramatic_quiet_since > 0.0 and (now_mono - self._dramatic_quiet_since) >= 2.2):
                            self._dramatic_rec_active = False
                            self._dramatic_quiet_since = 0.0
                            self._last_dramatic_clip_mono = now_mono
                            self._finish_auto_recording()
                        else:
                            self.recorder.write_frame(
                                bgr,
                                d_track_dict,
                                self.stage.get_positions_snapshot(),
                                scene_dict=scene_info,
                            )
                    elif (not safety_paused_now) and (not self.recorder.is_recording) and dramatic_now.get("active") and (now_mono - self._last_dramatic_clip_mono) >= 8.0 and (now_mono - max(self._last_z_moving_mono, self._camp_last_z_step_mono)) >= 2.5:
                        try:
                            preroll_bgr = self.camera.get_preroll_frames(max_seconds=2.0) if hasattr(self.camera, "get_preroll_frames") else None
                            preroll_jpg = None if preroll_bgr else self.camera.get_preroll_jpegs(max_seconds=2.0)
                            use_cinema_dramatic = bool(camp_xy_mode and self._zoom_setting in ("auto", "1.0") and w >= 1600)
                            if use_cinema_dramatic:
                                self._clip_locked_zoom = 1.0
                            elif self._zoom_setting == "auto":
                                self._clip_locked_zoom = 1.25
                            else:
                                try:
                                    self._clip_locked_zoom = float(np.clip(float(self._zoom_setting), 1.0, 2.5))
                                except Exception:
                                    self._clip_locked_zoom = 1.0
                            clip_z = float(self._clip_locked_zoom)
                            clip_look = self._look_mode if self._contrast_enhance else "raw"
                            clip_still_fn = lambda img, _lk=clip_look: self._enhance_clip_still_bgr(img, fixed_look=_lk)
                            if use_cinema_dramatic:
                                clip_enh_fn = clip_still_fn
                            else:
                                clip_enh_fn = lambda img, _z=clip_z, _lk=clip_look: self._render_clip_frame_bgr(img, fixed_zoom=_z, fixed_look=_lk)
                            enc_id = self.recorder.start(
                                frame_shape=(h, w),
                                fps=20.0,
                                objective=obj_name,
                                track_id=0,
                                preroll_jpegs=preroll_jpg,
                                preroll_frames=preroll_bgr,
                                sharp_frame_thresh=sharp_track_min,
                                enhance_fn=clip_enh_fn,
                                enhance_still_fn=clip_still_fn,
                                max_encode_fps=20.0,
                                cinema_tripod_1080p=use_cinema_dramatic,
                            )
                            self._dramatic_rec_active = True
                            self._dramatic_quiet_since = 0.0
                            self._active_clip_taxon = ("Large Organism / Event", 0.72)
                            self._log("ok", f"Recording dramatic arrival {enc_id} (scene_delta={dramatic_now['changed_pct']:.1f}%, blob={dramatic_now['max_blob_pct']:.1f}%, D~{d_diam:.0f}um)")
                            self.recorder.write_frame(bgr, d_track_dict, self.stage.get_positions_snapshot(), scene_dict=scene_info)
                        except Exception as exc:
                            self._log("error", f"Dramatic recorder start failed: {exc}")
                elif self.recorder.is_recording and (not self._manual_direct_rec) and (locked is None or not auto_record):
                    if auto_record and camp_xy_mode and (now_mono < self._habitat_outro_until) and (not is_suppressed) and self.recorder.active_duration_s < 28.0:
                        # Roll peaceful tripod habitat outro frames (and catch any new swimmer entering frame!)
                        self.recorder.write_frame(
                            bgr,
                            None,
                            self.stage.get_positions_snapshot(),
                            scene_dict=scene_info,
                        )
                    else:
                        border_clip_streak = 0
                        self._dramatic_rec_active = False
                        self._habitat_outro_until = 0.0
                        self._finish_auto_recording()

                # Speed-Adaptive Backlash-Observer Smith-Predictor Visual Servoing & Z-Focus Chasing
                # Automatically shifts into high-rate (10-13 Hz) latency-aligned dead-beat pursuit for fast
                # swimmers (>=28 um/s, up to 350+ um/s!) while staying tripod-steady on calm organisms!
                # Critically-Damped In-Flight Goal-Committed Pursuit Controller (Zero Double-Commanding & Zero Backlash Hunting!)
                dx_deg = dy_deg = dz_deg = 0.0
                pending_stream_cmd: Optional[tuple[float, float, float]] = None
                pending_patrol_cmd: Optional[tuple[Optional[float], Optional[float], Optional[float]]] = None
                if locked is not None and mode in ("track_dry_run", "track_live", "autonomous"):
                    spd_um_locked = locked.speed_px_s * um_per_px
                    is_active_swimmer = spd_um_locked >= 18.0
                    is_fast_chase = spd_um_locked >= 30.0
                    is_turbo_chase = spd_um_locked >= 65.0
                    is_user_pin = (self._user_locked_id is not None and locked.track_id == self._user_locked_id)
                    sup_now_str = str(metrics.get("suppressed") or "")
                    shift_ncc_now = float(metrics.get("shift_ncc") or 0.0)
                    w_disp_ff = locked.world_net_disp_window_px(ts, window_s=1.8)
                    # Velocity feedforward requires genuine world displacement (>=20 px if history populated)
                    # so static split/merge boulder jitter NEVER fires bogus feedforward kicks!
                    truly_moving_world = (len(locked.world_hist) < 8) or (w_disp_ff >= 20.0)
                    # In sparse obsidian darkfield (97% black water), background phase-correlation NCC
                    # naturally sits at 0.35-0.60 during XY glides; keep Kalman velocity lead & edge-urgency alive!
                    chase_ncc_min = 0.38 if (self._look_mode == "darkfield") else 0.62
                    vel_clean = (
                        locked.misses == 0
                        and truly_moving_world
                        and sup_now_str not in ("FOCUS/ZOOM", "EXPOSURE", "XY-JOG")
                        and (
                            (settled_frames_now >= 2)
                            or (settled_frames_now >= 1 and locked.age_frames >= 5)
                            or (sup_now_str == "XY-CHASE" and shift_ncc_now >= chase_ncc_min)
                        )
                        and spd_um_locked >= 18.0
                    )
                    ff_lead = (0.30 if is_turbo_chase else (0.25 if is_fast_chase else 0.14)) if vel_clean else 0.0
                    v_ff_x = float(np.clip(locked.vx_px_s, -700.0, 700.0)) if vel_clean else 0.0
                    v_ff_y = float(np.clip(locked.vy_px_s, -700.0, 700.0)) if vel_clean else 0.0
                    aim_x = locked.cx + v_ff_x * ff_lead
                    aim_y = locked.cy + v_ff_y * ff_lead
                    if group_peers and not is_fast_chase and not is_user_pin:
                        grp_x = float(np.mean([p.cx for p in group_peers]))
                        grp_y = float(np.mean([p.cy for p in group_peers]))
                        w_grp = 0.45 if len(group_peers) >= 2 else 0.38
                        aim_x = (1.0 - w_grp) * aim_x + w_grp * grp_x
                        aim_y = (1.0 - w_grp) * aim_y + w_grp * grp_y
                        aim_x = float(np.clip(aim_x, locked.cx - w * 0.25, locked.cx + w * 0.25))
                        aim_y = float(np.clip(aim_y, locked.cy - h * 0.25, locked.cy + h * 0.25))
                    ex = aim_x - cx0
                    ey = aim_y - cy0
                    # Pure position error (without FF) used to gate backlash reversals so FF alone NEVER bangs backlash!
                    pos_ex = locked.cx - cx0
                    pos_ey = locked.cy - cy0
                    err_mag = math.hypot(ex, ey)
                    pos_err_mag = math.hypot(pos_ex, pos_ey)
                    self._prev_err_xy = (ex, ey)

                    # Predictive + Position-Backed Edge-Escape Guard:
                    # Fires on EITHER predictive time-to-border < 1.30 s OR physical proximity (<145 px)
                    # while chasing/pinned so transient darkfield NCC dips never let a swimmer walk off-screen!
                    t_border = 99.0
                    margin_b = 75.0 * res_scale
                    if locked.misses == 0 and vel_clean:
                        if v_ff_x > 12.0:
                            t_border = min(t_border, max(0.0, (w - margin_b - locked.cx) / v_ff_x))
                        elif v_ff_x < -12.0:
                            t_border = min(t_border, max(0.0, (locked.cx - margin_b) / (-v_ff_x)))
                        if v_ff_y > 12.0:
                            t_border = min(t_border, max(0.0, (h - margin_b - locked.cy) / v_ff_y))
                        elif v_ff_y < -12.0:
                            t_border = min(t_border, max(0.0, (locked.cy - margin_b) / (-v_ff_y)))
                    near_edge_margin = 145.0 * res_scale
                    phys_near_edge = (
                        locked.misses == 0
                        and (is_fast_chase or is_user_pin)
                        and (
                            locked.cx <= near_edge_margin
                            or locked.cx >= (w - near_edge_margin)
                            or locked.cy <= near_edge_margin
                            or locked.cy >= (h - near_edge_margin)
                        )
                    )
                    edge_urgent = (vel_clean and (spd_um_locked >= 26.0) and (t_border < 1.30)) or phys_near_edge

                    rare_xy_follow_now, _rare_xy_why = self.should_smooth_xy_follow_rare(
                        locked,
                        (w, h),
                        mode=mode,
                        camp_xy=bool(self._mission.get("camp_xy", False)),
                        is_user_pin=is_user_pin,
                        objective=obj_name,
                        um_per_px=um_per_px,
                    )
                    is_cinema_follow_mode = rare_xy_follow_now or (
                        (not camp_xy_mode) and (str(self._mission.get("preset") or "") in ("cinema_follow", "macro_40x"))
                    )
                    in_rec_safe_zone = (
                        self.recorder.is_recording
                        and (not rare_xy_follow_now)
                        and (not is_fast_chase or is_cinema_follow_mode)
                        and (not is_user_pin or is_cinema_follow_mode)
                        and (
                            ((320.0 if (is_cinema_follow_mode and obj_name in ("40x", "100x")) else (360.0 if is_cinema_follow_mode else 230.0)) * res_scale)
                            <= locked.cx
                            <= (w - (320.0 if (is_cinema_follow_mode and obj_name in ("40x", "100x")) else (360.0 if is_cinema_follow_mode else 230.0)) * res_scale)
                        )
                        and (
                            ((190.0 if (is_cinema_follow_mode and obj_name in ("40x", "100x")) else (210.0 if is_cinema_follow_mode else 150.0)) * res_scale)
                            <= locked.cy
                            <= (h - (190.0 if (is_cinema_follow_mode and obj_name in ("40x", "100x")) else (210.0 if is_cinema_follow_mode else 150.0)) * res_scale)
                        )
                    )
                    eff_deadband = (
                        18.0 if is_turbo_chase
                        else (22.0 if (is_fast_chase or is_user_pin or rare_xy_follow_now) else (28.0 if is_active_swimmer else self._deadband_px))
                    ) * res_scale

                    # HARD ANTI-RUNAWAY INTERLOCK + BRIEF VELOCITY COAST-THROUGH (1-5 missed frames on turbo):
                    # When a confirmed fast swimmer suffers brief pan blur or crosses bright debris,
                    # coast-pursue gently along its last clean velocity instead of freezing XY dead and losing it!
                    in_frame_ok = (4.0 <= locked.cx <= (w - 4.0)) and (4.0 <= locked.cy <= (h - 4.0))
                    max_coast_misses = 5 if is_turbo_chase else 4
                    coast_ok = (
                        (1 <= locked.misses <= max_coast_misses)
                        and in_frame_ok
                        and (locked.age_frames >= 6)
                        and truly_moving_world
                        and (spd_um_locked >= 30.0)
                        and (sup_now_str not in ("EXPOSURE", "XY-JOG"))
                    )
                    track_valid_for_xy = (
                        (locked.misses == 0)
                        and in_frame_ok
                        and (locked.focus_score > 1.0)
                        and (sup_now_str != "EXPOSURE")
                    )
                    kp_scale = max(0.45, self._kp_xy / 0.62)
                    block_tripod_xy = bool(
                        (camp_xy_mode and (not is_user_pin) and (not rare_xy_follow_now))
                        or (self.recorder.is_recording and bool(getattr(self.recorder, "_cinema_tripod_1080p", False)))
                    )
                    if (not track_valid_for_xy and not coast_ok) or block_tripod_xy:
                        # Habitat Watch tripod mode: NEVER yank XY motors mid-clip! Keep camera rock-steady!
                        raw_dx = raw_dy = 0.0
                    elif coast_ok:
                        # Damped predictive coast-through (<=0.58 deg/step, decays with miss count -> zero runaway)
                        decay = (0.60 if is_turbo_chase else 0.55) * (0.80 ** (locked.misses - 1))
                        c_vx = float(np.clip(locked.vx_px_s, -650.0, 650.0))
                        c_vy = float(np.clip(locked.vy_px_s, -650.0, 650.0))
                        c_ex = (locked.cx + c_vx * 0.14) - cx0
                        c_ey = (locked.cy + c_vy * 0.14) - cy0
                        cmd_slide = mat @ np.array([c_ex * decay * kp_scale, c_ey * decay * kp_scale], dtype=np.float64)
                        cap_c = min(0.58 if is_turbo_chase else 0.55, self._max_step_deg * 0.85)
                        raw_dx = float(np.clip(cmd_slide[0], -cap_c, cap_c))
                        raw_dy = float(np.clip(cmd_slide[1], -cap_c * self._y_gear_scale, cap_c * self._y_gear_scale))
                    elif edge_urgent:
                        lead_x = locked.cx + v_ff_x * (0.30 if is_cinema_follow_mode else 0.38) - cx0
                        lead_y = locked.cy + v_ff_y * (0.30 if is_cinema_follow_mode else 0.38) - cy0
                        g_urg = (0.56 if is_cinema_follow_mode else 0.78) * kp_scale
                        cmd_slide = mat @ np.array([lead_x * g_urg, lead_y * g_urg], dtype=np.float64)
                        max_x_urg = min(0.52, self._max_step_deg) if is_cinema_follow_mode else (self._max_step_deg * 1.35)
                        max_y_urg = max_x_urg * self._y_gear_scale
                        raw_dx = float(np.clip(cmd_slide[0], -max_x_urg, max_x_urg))
                        raw_dy = float(np.clip(cmd_slide[1], -max_y_urg, max_y_urg))
                    elif (not in_rec_safe_zone) and (pos_err_mag > eff_deadband or (vel_clean and err_mag > eff_deadband * 1.15)):
                        # Smith-Predictor balanced tracking authority; cinema_follow & rare XY follow use gentle
                        # silky pan damping so 14-28s creature follows glide smoothly without stepper-hunting!
                        if is_cinema_follow_mode:
                            kp_eff = (0.50 if is_fast_chase else (0.44 if rare_xy_follow_now else 0.42)) * kp_scale
                            step_cap_x = (
                                min(0.28, self._max_step_deg * 0.65)
                                if obj_name in ("40x", "100x")
                                else min(0.42, self._max_step_deg * 0.85)
                            )
                            cmd_slide = mat @ np.array([ex * kp_eff, ey * kp_eff], dtype=np.float64)
                            raw_dx = float(np.clip(cmd_slide[0], -step_cap_x, step_cap_x))
                            raw_dy = float(np.clip(cmd_slide[1], -step_cap_x * self._y_gear_scale, step_cap_x * self._y_gear_scale))
                            if rare_xy_follow_now and self.recorder.is_recording and (abs(raw_dx) > 0.02 or abs(raw_dy) > 0.02):
                                self.recorder.mark_rare_followed()
                        else:
                            kp_eff = (
                                0.78 if is_turbo_chase
                                else (0.72 if is_fast_chase else (0.60 if (is_active_swimmer or is_user_pin) else 0.48))
                            ) * kp_scale
                            cmd_slide = mat @ np.array([ex * kp_eff, ey * kp_eff], dtype=np.float64)
                            step_mult = 1.25 if is_turbo_chase else (1.15 if is_fast_chase else 1.0)
                            raw_dx = float(np.clip(cmd_slide[0], -self._max_step_deg * step_mult, self._max_step_deg * step_mult))
                            max_y_step = self._max_step_deg * self._y_gear_scale * step_mult
                            raw_dy = float(np.clip(cmd_slide[1], -max_y_step, max_y_step))
                    else:
                        raw_dx = raw_dy = 0.0

                    # Pure position-only slide error (used to enforce error-gated backlash reversals!)
                    pos_slide = mat @ np.array([pos_ex, pos_ey], dtype=np.float64)

                    # Hard-Interlock Z-Chase against normal XY motion blur, PLUS proactive parallel relative-drop Z rescue
                    # whenever a crisp darkfield swimmer softens below 58% of its rolling peak!
                    # NEVER waste Z-dives on missed tracks or stalled/static dirt specks!
                    raw_dz = 0.0
                    z_init_ref = self._user_locked_init_spd_um if is_user_pin else self._locked_init_spd_um
                    z_acq_age = now_mono - (self._user_locked_mono if is_user_pin else self._locked_acq_mono)
                    z_wdisp_um = locked.world_net_disp_window_px(ts, window_s=1.6) * um_per_px
                    target_stalled_for_z = (
                        (z_init_ref >= 30.0 and spd_um_locked < 14.0)
                        or (z_init_ref >= 30.0 and z_acq_age >= 1.6 and len(locked.world_hist) >= 6 and z_wdisp_um < 14.0)
                    )
                    # On high-mag (40x/100x) in Habitat Camp (`camp_xy_mode`), keep Z locked to the habitat
                    # focal plane; in `macro_40x` pre-record acquisition, also avoid micro-dithering Z when
                    # the target is already sharp enough to trigger recording (prevents resetting z_step_quiet!).
                    high_mag_camp_lock = bool(
                        obj_name in ("40x", "100x")
                        and (not is_user_pin)
                        and (
                            camp_xy_mode
                            or (
                                (not self.recorder.is_recording)
                                and str(self._mission.get("preset") or "") == "macro_40x"
                                and locked.focus_score >= (clip_start_solo * 0.80)
                            )
                        )
                    )
                    camp_10x_rec_lock = bool(
                        obj_name == "10x"
                        and camp_xy_mode
                        and self.recorder.is_recording
                        and (not is_user_pin)
                        and scene_sharp_now >= 180.0
                    )
                    if z_chase and (not high_mag_camp_lock) and (not camp_10x_rec_lock) and (not target_stalled_for_z) and locked.misses == 0:
                        xy_settled_for_z = (not xy_moving) and ((now_mono - self._last_xy_moving_mono) >= 0.28)
                        sh_mag_now = float(metrics.get("shift_mag_px") or 0.0)
                        z_rel_drop = (
                            (locked.focus_score < 950.0 and self.z_chaser._peak_focus >= 900.0 and locked.focus_score < self.z_chaser._peak_focus * 0.30)
                            or (locked.focus_score < z_chase_base_min * 0.75)
                        )
                        z_emergency_blur = (
                            z_rel_drop
                            and (locked.misses == 0)
                            and (sh_mag_now < 28.0 * res_scale)
                        )
                        if self.recorder.is_recording:
                            if xy_settled_for_z and locked.focus_score < (z_chase_base_min * 0.65):
                                z_rec_soft_streak += 1
                            else:
                                z_rec_soft_streak = 0
                            allow_z_now = (xy_settled_for_z or z_emergency_blur) and (locked.misses == 0) and (z_rec_soft_streak >= 10 or z_emergency_blur)
                        else:
                            z_rec_soft_streak = 0
                            allow_z_now = (
                                (xy_settled_for_z or z_emergency_blur)
                                and (locked.misses == 0)
                                and in_frame_ok
                                and (pos_err_mag <= (340.0 if z_emergency_blur else 260.0) * res_scale)
                            )
                        if allow_z_now:
                            signed_hint = self._predict_z_direction(bgr, bbox=locked.bbox)
                            # 3D slide-tilt gradient feed-forward hint for cross-slide mobile chases:
                            # biases Z-probe toward the true physical focal plane slope instead of blind guessing!
                            dz_tilt_need = 0.0
                            tilt_ab = self._slide_tilt_ab
                            if tilt_ab is not None and pos_now.get("X") is not None and pos_now.get("Y") is not None:
                                cx_st, cy_st = float(pos_now["X"]), float(pos_now["Y"])
                                if self._z_tilt_anchor_xy is None:
                                    self._z_tilt_anchor_xy = (cx_st, cy_st)
                                else:
                                    dz_tilt_need = (
                                        tilt_ab[0] * (cx_st - self._z_tilt_anchor_xy[0])
                                        + tilt_ab[1] * (cy_st - self._z_tilt_anchor_xy[1])
                                    )
                                    if signed_hint == 0 and abs(dz_tilt_need) >= 1.2:
                                        signed_hint = 1 if dz_tilt_need > 0.0 else -1
                            m_zstrat = str(self._mission.get("z_strategy", "dive_oof"))
                            if m_zstrat == "dive_oof" and locked.focus_score < 260.0:
                                d_boost = 2.0
                                if signed_hint == 0:
                                    band_z = obj_cfg.get("focus_band_deg")
                                    z_now_val = pos_now.get("Z")
                                    if isinstance(band_z, list) and len(band_z) == 2 and z_now_val is not None:
                                        signed_hint = -1 if float(z_now_val) >= 0.5 * (band_z[0] + band_z[1]) else 1
                            elif m_zstrat == "hold_plane":
                                d_boost = 0.75
                            else:
                                d_boost = 1.10
                            raw_dz = self.z_chaser.step(
                                locked.focus_score,
                                obj_name,
                                dt,
                                signed_dir_hint=signed_hint,
                                target_sharp=sharp_track_min,
                                dive_boost=d_boost,
                            )
                            # Monotonic upward tilt feed-forward (zero Z backlash reversal!) when chasing upslope
                            if abs(raw_dz) < 0.45 and dz_tilt_need >= 2.4 and (not self.recorder.is_recording or locked.focus_score < z_chase_base_min):
                                raw_dz = float(min(1.25, dz_tilt_need * 0.65))
                            # Keep same-direction chase micro-dithers tightly capped (<=1/3 DOF: 0.90 deg on 40x, 1.25 deg on 10x),
                            # while allowing genuine backlash-compensated direction reversals to clear the physical Z deadzone
                            # (prevents one-way backlash ratcheting off focus on 40x!).
                            same_dir_cap = 0.90 if obj_name in ("40x", "100x") else 1.25
                            if getattr(self.z_chaser, "last_was_reversal", False):
                                rev_cap = same_dir_cap + max(0.0, float(self._z_backlash_deg))
                                raw_dz = float(np.clip(raw_dz, -rev_cap, rev_cap))
                            else:
                                raw_dz = float(np.clip(raw_dz, -same_dir_cap, same_dir_cap))
                            if abs(raw_dz) >= 0.45 and pos_now.get("X") is not None and pos_now.get("Y") is not None:
                                self._z_tilt_anchor_xy = (float(pos_now["X"]), float(pos_now["Y"]))
                        # Enforce >=0.45 deg minimum Z motor step deadband so sub-encoder 0.059 deg ticks
                        # NEVER fire empty stream_delta_deg calls or useless FOCUS/ZOOM suppression!
                        if abs(raw_dz) < 0.45:
                            raw_dz = 0.0

                    self._smooth_cmd["X"] = raw_dx
                    self._smooth_cmd["Y"] = raw_dy
                    self._smooth_cmd["Z"] = raw_dz
                    dz_deg = raw_dz
                    self._last_cmd_deg = {"X": 0.0, "Y": 0.0, "Z": round(dz_deg, 3)}

                    pending_stream_cmd: Optional[tuple[float, float, float]] = None
                    eff_interval = 0.06 if (is_turbo_chase or edge_urgent) else (0.08 if is_fast_chase else (0.14 if (is_active_swimmer or is_user_pin) else 0.30))
                    if (
                        mode in ("track_live", "autonomous")
                        and ((now_mono - self._last_servo_mono) >= eff_interval or abs(dz_deg) >= 0.45)
                        and (abs(raw_dx) > 0.02 or abs(raw_dy) > 0.02 or abs(dz_deg) >= 0.45)
                    ):
                        # Non-blocking axis readiness snapshot (never stalls vision loop on serial I/O!)
                        if hasattr(self.stage, "get_axis_readiness_snapshot"):
                            st_ax = self.stage.get_axis_readiness_snapshot()
                        else:
                            st_ax = {a["name"]: a for a in self.stage.get_status()["axes"]}
                        mx_now = float(pos_now.get("X") or 0.0)
                        my_now = float(pos_now.get("Y") or 0.0)
                        sx_now = self._xy_slide_pos.get("X")
                        sy_now = self._xy_slide_pos.get("Y")
                        if sx_now is None:
                            sx_now = mx_now
                        if sy_now is None:
                            sy_now = my_now
                        base_sx = sx_cam if sx_cam is not None else (sx_exp if sx_exp is not None else sx_now)
                        base_sy = sy_cam if sy_cam is not None else (sy_exp if sy_exp is not None else sy_now)

                        # Project per-frame image shift onto X and Y axes independently so X moving NEVER blocks
                        # Y from reversing (or vice versa) — kills the 1.69s Y starvation & 0.73s X starvation!
                        sh_pair = metrics.get("stage_shift_px") or [0.0, 0.0]
                        ax_opt_deg = mat @ np.array([-float(sh_pair[0]), -float(sh_pair[1])], dtype=np.float64)

                        # TRUE DECOUPLED SIMULTANEOUS 2-AXIS SMITH-PREDICTOR PURSUIT:
                        # - desired_slide_abs = s_cam(t - 165ms) + d_sl_want cancels in-flight camera/creep lag!
                        # - Each axis settles & reverses independently based on its OWN motor + optical velocity!
                        # - High-urgency boost (pos_err >= 260px or edge_urgent) eliminates startup & burst escape!
                        high_err_boost = edge_urgent or (pos_err_mag >= (260.0 * res_scale))
                        dx_motor = dy_motor = 0.0
                        for ax_name, d_sl_want, p_sl_err, m_now, s_now, b_s, ax_opt_step, ax_info in (
                            ("X", raw_dx, float(pos_slide[0]), mx_now, sx_now, base_sx, float(ax_opt_deg[0]), st_ax["X"]),
                            ("Y", raw_dy, float(pos_slide[1]), my_now, sy_now, base_sy, float(ax_opt_deg[1]), st_ax["Y"]),
                        ):
                            if not (ax_info["homed"] or ax_info["min_deg"] is not None):
                                continue
                            if abs(d_sl_want) < 0.06:
                                continue
                            desired_slide_abs = b_s + d_sl_want
                            committed = self._committed_slide_target.get(ax_name)
                            cur_move_dir = self._last_xy_dir.get(ax_name, 0)
                            ax_opt_settled = abs(ax_opt_step) < 0.055  # < ~16 px/frame along THIS axis only!
                            ax_idle_dt = now_mono - self._axis_last_moving_mono.get(ax_name, 0.0)
                            # Early hairpin-turn reversal flush on THIS axis (completely independent of the other axis!)
                            hairpin_idle_req = 0.09 if (is_fast_chase or edge_urgent) else 0.14
                            hairpin_flip = (
                                (not ax_info["moving"])
                                and ax_opt_settled
                                and (cur_move_dir != 0)
                                and ((p_sl_err * cur_move_dir) <= -0.32)
                                and (ax_idle_dt >= hairpin_idle_req)
                            )
                            ax_settled = (
                                (not ax_info["moving"])
                                and (
                                    hairpin_flip
                                    or (
                                        (now_mono >= self._axis_settle_mono.get(ax_name, 0.0))
                                        and (ax_idle_dt >= (0.16 if (is_fast_chase or edge_urgent) else 0.22))
                                    )
                                )
                            )
                            if ax_settled:
                                self._committed_slide_target[ax_name] = None
                                rem_slide = desired_slide_abs - s_now
                                if abs(rem_slide) < 0.06:
                                    continue
                                half_b = 0.5 * float(self._xy_backlash_deg.get(ax_name, 0.0))
                                want_dir = 1 if rem_slide > 0 else -1
                                flank_off = m_now - s_now
                                is_reversal = (want_dir * flank_off) < -(half_b * 0.25)
                                rev_thr = 0.20 if high_err_boost else (0.22 if is_fast_chase else 0.34)
                                if is_reversal and ((not ax_opt_settled) or abs(p_sl_err) < rev_thr or (p_sl_err * want_dir) <= 0.0):
                                    continue
                                # Scale reversals gently (0.78x) & cap PHYSICAL SLIDE move (<=0.74 X / 0.68 Y) so initial
                                # & reversal steps stay <=85 px/frame with shift_ncc >= 0.85 and ZERO blur drops!
                                eff_rem = rem_slide * (0.78 if is_reversal else 1.0)
                                if is_reversal:
                                    slide_rev_cap = 0.84 if edge_urgent else (0.74 if ax_name == "X" else 0.68)
                                    eff_rem = float(np.clip(eff_rem, -slide_rev_cap, slide_rev_cap))
                                dm = self._slide_delta_to_motor_delta(ax_name, eff_rem, m_now, reverse_thresh=0.04)
                                if abs(dm) >= 0.08:
                                    self._committed_slide_target[ax_name] = s_now + eff_rem
                                    blank_s = (0.22 if (is_fast_chase or edge_urgent) else 0.30) if is_reversal else 0.14
                                    self._axis_settle_mono[ax_name] = now_mono + blank_s
                                    self._axis_last_moving_mono[ax_name] = now_mono
                                    if is_reversal:
                                        self._axis_last_rev_mono[ax_name] = now_mono
                                    if ax_name == "X":
                                        dx_motor = dm
                                    else:
                                        dy_motor = dm
                            else:
                                # Axis is currently gliding -> continuously extend forward in SAME direction ONLY!
                                if committed is None:
                                    continue
                                if (now_mono - self._axis_last_rev_mono.get(ax_name, 0.0)) < (0.14 if (is_fast_chase or edge_urgent) else 0.22):
                                    continue
                                extra = desired_slide_abs - committed
                                ext_thr = 0.14 if high_err_boost else (0.18 if is_fast_chase else 0.26)
                                if (
                                    cur_move_dir != 0
                                    and (extra * cur_move_dir) >= ext_thr
                                    and (ax_idle_dt >= 0.10 or abs(extra) >= 0.28)
                                ):
                                    rem_slide = float(np.clip(desired_slide_abs - s_now, -0.85, 0.85))
                                    dm = self._slide_delta_to_motor_delta(ax_name, rem_slide, m_now, reverse_thresh=99.0)
                                    if abs(dm) >= 0.10:
                                        self._committed_slide_target[ax_name] = s_now + rem_slide
                                        self._axis_settle_mono[ax_name] = now_mono + 0.16
                                        self._axis_last_moving_mono[ax_name] = now_mono
                                        if ax_name == "X":
                                            dx_motor = dm
                                        else:
                                            dy_motor = dm

                        if abs(dx_motor) >= 0.08 or abs(dy_motor) >= 0.08 or abs(dz_deg) >= 0.45:
                            self._last_servo_mono = now_mono
                            if abs(dx_motor) >= 0.08 or abs(dy_motor) >= 0.08:
                                self._xy_settle_after_move_mono = max(self._xy_settle_after_move_mono, now_mono + 0.14)
                            self._last_cmd_deg = {"X": round(dx_motor, 3), "Y": round(dy_motor, 3), "Z": round(dz_deg, 3)}
                            pending_stream_cmd = (dx_motor, dy_motor, dz_deg)
                else:
                    pending_stream_cmd = None
                    pending_patrol_cmd = None
                    pending_patrol_focus: Optional[tuple[str, str]] = None
                    pending_patrol_shadow: Optional[tuple[tuple[int, int, int, int], str]] = None
                    pending_hs_snap: Optional[dict[str, Any]] = None
                    self._last_cmd_deg = {"X": 0.0, "Y": 0.0, "Z": 0.0}
                    if safety_paused_now:
                        pass
                    elif mode == "autonomous":
                        if obj_name in ("40x", "100x") and (not xy_moving) and (not z_moving) and (not is_suppressed):
                            self._oof_shadow_info = detect_oof_macro_shadow(bgr)
                        else:
                            self._oof_shadow_info = {"detected": False}
                        patrol_act = self._step_autonomous_patrol_locked(
                            now_mono,
                            xy_moving=xy_moving,
                            z_moving=z_moving,
                            frame_sharpness=float(_fm.get("specimen_score", 0.0)),
                        )
                        if self._pending_hotspot_snap is not None:
                            pending_hs_snap = self._pending_hotspot_snap
                            self._pending_hotspot_snap = None
                        if isinstance(patrol_act, tuple) and len(patrol_act) == 3 and patrol_act[0] == "FOCUS_PULL":
                            pending_patrol_focus = (str(patrol_act[1]), str(patrol_act[2]))
                        elif isinstance(patrol_act, tuple) and len(patrol_act) == 3 and patrol_act[0] == "SHADOW_DIVE":
                            pending_patrol_shadow = (patrol_act[1], str(patrol_act[2]))
                        else:
                            pending_patrol_cmd = patrol_act
                    elif mode != "off":
                        self._auto_state = "OBSERVE"

            # Save compact rolling visual hotspot snapshot OUTSIDE lock (zero FPS/HTTP impact, max 24 files)
            if locked is None and pending_hs_snap is not None:
                try:
                    hs_dir = Path(self.catalog.encounters_dir).parent / "tmp_hotspots"
                    hs_dir.mkdir(parents=True, exist_ok=True)
                    hs_img = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA) if bgr.shape[1] > 960 else bgr
                    ts_hs = datetime.now().strftime("%Y%m%d_%H%M%S")
                    hs_name = (
                        f"hs_{ts_hs}_{pending_hs_snap['surface']}_aoi{int(pending_hs_snap['aoi'])}"
                        f"_s{int(pending_hs_snap['sharp'])}_X{pending_hs_snap['x']:+.1f}_Y{pending_hs_snap['y']:+.1f}_Z{pending_hs_snap['z']:+.1f}.jpg"
                    )
                    cv2.imwrite(str(hs_dir / hs_name), hs_img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                    old_hs = sorted(hs_dir.glob("hs_*.jpg"))
                    for stale_p in old_hs[:-24]:
                        try:
                            stale_p.unlink()
                        except Exception:
                            pass
                except Exception:
                    pass

            # Dispatch Dynamixel commands OUTSIDE autonomy._lock so HTTP/MJPEG threads NEVER block!
            if pending_stream_cmd is not None:
                self.stage.stream_delta_deg(
                    pending_stream_cmd[0],
                    pending_stream_cmd[1],
                    pending_stream_cmd[2],
                    allow_z_channel_clamp=True,
                )
            elif locked is None and pending_patrol_focus is not None:
                self._launch_patrol_focus_pull(pending_patrol_focus[0], pending_patrol_focus[1])
            elif locked is None and pending_patrol_shadow is not None:
                self._launch_patrol_shadow_dive(pending_patrol_shadow[0], pending_patrol_shadow[1])
            elif locked is None and pending_patrol_cmd is not None:
                ptx, pty, ptz = pending_patrol_cmd
                try:
                    if ptx is not None:
                        self.stage.move_abs("X", ptx)
                    if pty is not None:
                        self.stage.move_abs("Y", pty)
                    if ptz is not None:
                        self.stage.move_abs("Z", ptz)
                except Exception:
                    pass

    def _sync_xy_slide_observer(self, pos_now: dict[str, Optional[float]], mono_ts: float) -> None:
        """Maintain backlash-aware physical slide position estimate from live X/Y motor encoders.

        Motor position `m` always sits within `[slide - B/2, slide + B/2]`. When `m` exceeds the
        engaged flank, the rack-and-pinion pushes `slide` directly; inside the deadband, `slide`
        stays stationary (preventing double-backlash commands and false encoder ego-shift priors).
        """
        for ax in ("X", "Y"):
            val = pos_now.get(ax)
            if val is None:
                continue
            m = float(val)
            half_b = 0.5 * float(self._xy_backlash_deg.get(ax, 0.0))
            prev = self._xy_slide_pos.get(ax)
            if prev is None:
                self._xy_slide_pos[ax] = m
            elif m > prev + half_b:
                self._xy_slide_pos[ax] = m - half_b
                self._last_xy_dir[ax] = 1
            elif m < prev - half_b:
                self._xy_slide_pos[ax] = m + half_b
                self._last_xy_dir[ax] = -1
        mx, my = pos_now.get("X"), pos_now.get("Y")
        sx, sy = self._xy_slide_pos.get("X"), self._xy_slide_pos.get("Y")
        if mx is not None and my is not None and sx is not None and sy is not None:
            self._xy_pos_history.append((mono_ts, float(mx), float(my), float(sx), float(sy)))

    def _slide_at_time(self, target_mono: float) -> tuple[Optional[float], Optional[float]]:
        """Linearly interpolate physical slide (sx, sy) at a past camera exposure timestamp."""
        hist = self._xy_pos_history
        if not hist:
            return self._xy_slide_pos.get("X"), self._xy_slide_pos.get("Y")
        if target_mono <= hist[0][0]:
            return hist[0][3], hist[0][4]
        if target_mono >= hist[-1][0]:
            return hist[-1][3], hist[-1][4]
        for i in range(len(hist) - 1, 0, -1):
            t1, _mx1, _my1, sx1, sy1 = hist[i]
            t0, _mx0, _my0, sx0, sy0 = hist[i - 1]
            if t0 <= target_mono <= t1:
                span = max(1e-5, t1 - t0)
                a = (target_mono - t0) / span
                return sx0 + a * (sx1 - sx0), sy0 + a * (sy1 - sy0)
        return hist[-1][3], hist[-1][4]

    def _slide_delta_to_motor_delta(
        self,
        axis: str,
        delta_slide: float,
        cur_motor: float,
        reverse_thresh: float = 0.18,
    ) -> float:
        """Convert desired physical slide move `delta_slide` into exact motor delta with backlash state.

        - Same direction as current engaged flank -> zero extra backlash.
        - Opposite direction >= `reverse_thresh` -> exact remaining deadband take-up + `delta_slide`
          (immune to double-backlash or premature pullback during 15 Hz streaming!).
        - Tiny opposite-direction noise < `reverse_thresh` -> returns 0.0 (no backlash chatter).
        """
        if abs(delta_slide) < 0.02:
            return 0.0
        half_b = 0.5 * float(self._xy_backlash_deg.get(axis, 0.0))
        slide = self._xy_slide_pos.get(axis)
        if slide is None:
            slide = cur_motor
            self._xy_slide_pos[axis] = slide
        want_dir = 1 if delta_slide > 0 else -1
        # Check if we would be reversing off the currently engaged flank on tiny sub-threshold noise
        flank_offset = cur_motor - slide  # +half_b when engaged +, -half_b when engaged -
        if (want_dir * flank_offset) < -(half_b * 0.25) and abs(delta_slide) < reverse_thresh:
            return 0.0
        target_motor = (slide + delta_slide) + want_dir * half_b
        self._last_xy_dir[axis] = want_dir
        return float(target_motor - cur_motor)

    def _apply_xy_backlash(self, axis: str, delta_deg: float) -> float:
        """Legacy helper retained for compatibility — adds reversal backlash take-up when direction flips."""
        if abs(delta_deg) < 0.02:
            return delta_deg
        new_dir = 1 if delta_deg > 0 else -1
        prev_dir = self._last_xy_dir.get(axis, 0)
        eff = delta_deg
        if prev_dir != 0 and new_dir != prev_dir:
            bl = float(self._xy_backlash_deg.get(axis, 0.0))
            eff = delta_deg + new_dir * bl
        self._last_xy_dir[axis] = new_dir
        return eff

    def _compute_opposite_surface_z(
        self,
        cur_z: float,
        target_surface: str,
        obj_name: str,
        cur_focus_ok: bool = True,
    ) -> Optional[float]:
        """Compute safe Z target (deg) for the opposite channel wall (`upper` <-> `lower`).

        Uses learned Upper/Lower Z anchors + channel thickness when available, otherwise objective-scaled
        channel depth (e.g. ~135 deg on 40x), strictly clamped inside safe limits & Crash Guard ceiling!
        If the current stop did NOT lock a real glass wall (`cur_focus_ok=False`, e.g. soft mid-column
        speck), prefers the last visually verified opposite-surface anchor rather than stepping off haze.
        """
        try:
            lo_lim, hi_lim, resolved_obj = self._resolve_z_sweep_bounds()
        except Exception:
            return None
        cal = self.stage.get_calibration()
        obj_k = str(obj_name or resolved_obj or "10x").strip().lower()
        obj_cfg = cal.get("objectives", {}).get(obj_k, {})
        z_up_sign = int(cal.get("z_up_sign", 1))
        cg_ceil = getattr(self.stage, "z_crash_ceiling_deg", None)
        if cg_ceil is None:
            cg_ceil = obj_cfg.get("z_ceiling_deg")

        safe_lo = float(lo_lim) + 6.0
        safe_hi = float(hi_lim) - 6.0
        if cg_ceil is not None:
            if z_up_sign >= 0:
                safe_hi = min(safe_hi, float(cg_ceil) - 18.0)
            else:
                safe_lo = max(safe_lo, float(cg_ceil) + 18.0)
        if safe_hi <= safe_lo + 16.0:
            return None

        sep_lo, sep_hi = (112.0, 152.0) if obj_k == "40x" else (35.0, 170.0)
        learned_target = self._patrol_lower_z if target_surface == "lower" else self._patrol_upper_z
        # If current surface failed to lock a real glass wall (e.g. mid-column haze or ceiling-clipped tilt),
        # NEVER step +/-135 deg off bogus unfocused haze into empty air (-2295 deg)!
        if not cur_focus_ok:
            if learned_target is not None:
                cand_fb = max(safe_lo, min(safe_hi, float(learned_target)))
                if 16.0 <= abs(cand_fb - float(cur_z)) <= (sep_hi + 18.0):
                    return round(cand_fb, 1)
            if obj_k == "40x" or learned_target is not None:
                return None

        # On 40x, if we are ALREADY within 35 deg of the learned Upper Coverglass Z, NEVER flip to "upper"
        # by subtracting 135 deg into empty air above the coverglass!
        if obj_k == "40x" and target_surface == "upper" and self._patrol_upper_z is not None:
            if abs(float(cur_z) - float(self._patrol_upper_z)) <= 35.0:
                return None

        # Step cleanly across the local water channel thickness from the current locally-focused wall
        # (channel depth ~135-137 deg on 40x stays nearly constant even when the slide tilts 75 deg corner-to-corner!).
        # Never let a stale far-corner scalar _patrol_upper_z/_patrol_lower_z drag us >22 deg off the local wall!
        default_sep = {"4x": 140.0, "10x": 85.0, "40x": 135.0, "100x": 65.0}.get(obj_k, 85.0)
        band = obj_cfg.get("focus_band_deg")
        if obj_k == "10x" and isinstance(band, list) and len(band) == 2 and (float(band[1]) - float(band[0])) >= 40.0:
            default_sep = min(130.0, max(45.0, float(band[1]) - float(band[0]) - 12.0))
        sep = (
            float(self._patrol_channel_sep_deg)
            if (self._patrol_channel_sep_deg is not None and sep_lo <= float(self._patrol_channel_sep_deg) <= sep_hi)
            else default_sep
        )
        # With z_up_sign >= 0: upper coverglass is MORE NEGATIVE, lower slide floor is MORE POSITIVE
        dir_sign = (1.0 if target_surface == "lower" else -1.0) * (1.0 if z_up_sign >= 0 else -1.0)
        raw_cand = float(cur_z) + dir_sign * sep
        # If we already proved +135 deg above upper has NO glass/bio plane (3 consecutive empty lower wide sweeps),
        # skip futile lower flips until next pump flush so 40x stays 100% on the sharp biological plane!
        if obj_k in ("10x", "40x") and target_surface == "lower" and self._patrol_skip_empty_lower:
            return None

        # On 40x, if coverglass tilt/bow puts the Lower Floor within 6 deg of (or beyond) the physical Crash Guard
        # ceiling, it is physically unreachable (safe_hi is cg_ceil - 18 deg) — return None instead of sweeping air!
        if obj_k == "40x" and target_surface == "lower" and cg_ceil is not None:
            overshoot_ceil = (raw_cand - float(cg_ceil)) * (1.0 if z_up_sign >= 0 else -1.0)
            if overshoot_ceil > -6.0:
                return None
        cand = max(safe_lo, min(safe_hi, raw_cand))
        # Only refine toward the cached scalar anchor if it agrees closely (<=22 deg) with the local channel wall
        if learned_target is not None:
            cand_l = max(safe_lo, min(safe_hi, float(learned_target)))
            if abs(cand_l - cand) <= 22.0 and abs(cand_l - float(cur_z)) >= 24.0:
                cand = cand_l
        if abs(cand - float(cur_z)) < 16.0:
            return None
        return round(cand, 1)

    def _launch_patrol_shadow_dive(self, bbox: tuple[int, int, int, int], obj_name: str) -> None:
        """Investigate a large out-of-focus background shadow/bokeh cloud in Z on 40x/100x.

        Sweeps gently into the fluid column (downward from Upper Coverglass, upward from Lower Slide Floor,
        strictly ceiling-clamped!) scoring sharpness directly inside the shadow ROI. Holds focus on any
        newly revealed mid-column macro organism; returns cleanly to the starting glass plane otherwise.
        """
        with self._lock:
            if self._patrol_pull_inflight or self._focus_busy or self.recorder.is_recording or self._mode != "autonomous":
                return
            self._patrol_pull_inflight = True
            self._focus_busy = True
            self._auto_state = "SHADOW-Z-DIVE"
            active_surf = str(self._patrol_active_surface or "upper")

        def _worker_shadow() -> None:
            z_start = None
            try:
                lo, hi, obj_k = self._resolve_z_sweep_bounds()
                cal = self.stage.get_calibration()
                z_up = int(cal.get("z_up_sign", 1))
                cg_c = getattr(self.stage, "z_crash_ceiling_deg", None) or cal.get("objectives", {}).get(obj_k, {}).get("z_ceiling_deg")
                hi_safe = min(hi - 4.0, float(cg_c) - 10.0) if (z_up >= 0 and cg_c is not None) else (hi - 4.0)
                lo_safe = lo + 4.0
                if hi_safe <= lo_safe + 4.0:
                    return
                cur_z, _mov, _tr = self.stage.read_axis_live("Z")
                z_start = float(cur_z)
                _sq0, _ts0, bgr0 = self.camera.get_latest_bgr()
                base_roi_s = self._score_frame_or_subject(bgr0, bbox) if bgr0 is not None else 0.0
                # Bias sweep INTO the water column (down -Z from upper coverglass, up +Z from lower floor)
                if active_surf == "upper":
                    sw_lo = max(lo_safe, z_start - 36.0)
                    sw_hi = min(hi_safe, z_start + 10.0)
                else:
                    sw_lo = max(lo_safe, z_start - 10.0)
                    sw_hi = min(hi_safe, z_start + 36.0)
                if (sw_hi - sw_lo) < 6.0:
                    return
                pts = np.linspace(sw_lo, sw_hi, 11).tolist()
                safe_pwm = min(380, int(getattr(self.stage, "_z_pwm_cap", 380)))
                z_pre = max(lo_safe, pts[0] - 6.0)
                self.stage.move_axis_and_wait("Z", z_pre, profile_velocity=20, profile_acceleration=8, goal_pwm=safe_pwm, timeout_s=6.0, tol_deg=1.2)
                best_z, best_s = z_start, base_roi_s
                for zp in pts:
                    if self._mode != "autonomous" or self.recorder.is_recording:
                        break
                    act_z = self.stage.move_axis_and_wait("Z", float(zp), profile_velocity=18, profile_acceleration=6, goal_pwm=safe_pwm, timeout_s=3.5, tol_deg=0.9)
                    time.sleep(0.10)
                    _sq, _ts, frm = self.camera.get_latest_bgr()
                    if frm is None:
                        continue
                    sc_roi = self._score_frame_or_subject(frm, bbox)
                    if sc_roi > best_s:
                        best_s = float(sc_roi)
                        best_z = float(act_z)
                revealed = bool(best_s >= max(380.0, base_roi_s * 1.65) and abs(best_z - z_start) >= 2.5)
                if revealed and self._mode == "autonomous":
                    try:
                        best_z, best_s = self._fine_polish_z(best_z, obj_k, lo_safe, hi_safe, bbox=bbox)
                    except Exception:
                        pass
                    with self._lock:
                        now_d = time.monotonic()
                        self._last_patrol_step_mono = now_d + 4.0  # Give tracker extra dwell to acquire newly revealed subject!
                        self._patrol_surface_arrived_mono = now_d
                        self._last_z_moving_mono = now_d
                        self._parked_bg_small = None
                        self._parked_bg_frames = 0
                        self.tracker.reset()
                    self._log("ok", f"Shadow Z-dive revealed sharp macro subject at Z={best_z:+.1f}° (ROI sharp {base_roi_s:.0f}->{best_s:.0f})")
                elif z_start is not None:
                    # No crisp mid-water specimen behind the shadow -> return smoothly to starting surface plane
                    self.stage.move_axis_and_wait("Z", float(np.clip(z_start, lo_safe, hi_safe)), profile_velocity=20, profile_acceleration=8, goal_pwm=safe_pwm, timeout_s=6.0, tol_deg=1.2)
                    with self._lock:
                        self._last_z_moving_mono = time.monotonic()
            except Exception as exc:
                self._log("warn", f"Shadow Z-dive skipped: {exc}")
            finally:
                with self._lock:
                    self._focus_busy = False
                    self._patrol_pull_inflight = False

        threading.Thread(target=_worker_shadow, name="autoscope-shadow-dive", daemon=True).start()

    def _launch_patrol_focus_pull(self, surface: str, obj_name: str) -> None:
        """Run a non-blocking bounded local quick_focus pull on arrival at a patrol XY stop or surface."""
        with self._lock:
            if self._patrol_pull_inflight or self._focus_busy or self.recorder.is_recording or self._mode != "autonomous":
                return
            self._patrol_pull_inflight = True
            self._auto_state = f"FOCUS-{surface.upper()}"

        obj_k = str(obj_name or "10x").strip().lower()
        span_q = {"4x": 160.0, "10x": 105.0, "40x": 52.0, "100x": 28.0}.get(obj_k, 60.0)
        # When our live 2D tilt plane Z(X,Y) is locked (>=3 sharp points on this surface) and we made a
        # local XY hop (<=14 deg from last sharp point), tighten 40x local-bubble to +/-12 deg so we
        # cut Z sweep travel & coupler slip torque in half while staying razor-sharp!
        if obj_k == "40x":
            plane_pts = self._patrol_upper_plane_pts if surface == "upper" else self._patrol_lower_plane_pts
            if len(plane_pts) >= 3:
                pos_now_q = self.stage.get_positions_snapshot()
                qx, qy = pos_now_q.get("X"), pos_now_q.get("Y")
                if qx is not None and qy is not None:
                    lx, ly, _lz = plane_pts[-1]
                    hop_xy_d = math.hypot(float(qx) - lx, float(qy) - ly)
                    if hop_xy_d <= 14.0:
                        span_q = 24.0
                    elif hop_xy_d <= 28.0:
                        span_q = 28.0
        min_anchor_sharp = 95.0 if obj_k in ("40x", "100x") else 55.0

        def _worker_pull() -> None:
            try:
                res = self.quick_focus(span_deg=span_q, full_range=False)
                new_z = res.get("z_deg")
                new_s = float(res.get("sharpness") or 0.0)
                # Active visual recovery: if coverglass bow or tilt pushed the glass wall outside the local bubble,
                # automatically widen ONCE to +/-70 deg (strictly ceiling-clamped) so we always find the true glass plane!
                # Never widen into turbulent water if the slide pump started running mid-pull, NEVER widen downward
                # when pinned against the Crash Guard ceiling, and NEVER waste 17s widening on crystal-clear freshly-flushed
                # glass when our local bubble ALREADY bracketed a verified surface anchor within +/-14 deg!
                pump_now_busy = bool(self.relay.get_status().get("running")) or (time.monotonic() < self._post_pump_settle_until)
                pinned_ceil = False
                already_bracketed_known_wall = False
                if obj_k == "40x" and new_z is not None:
                    cal_c = self.stage.get_calibration()
                    z_up_c = int(cal_c.get("z_up_sign", 1))
                    cg_c = getattr(self.stage, "z_crash_ceiling_deg", None) or cal_c.get("objectives", {}).get(obj_k, {}).get("z_ceiling_deg")
                    if cg_c is not None:
                        dist_c = (float(cg_c) - float(new_z)) * (1.0 if z_up_c >= 0 else -1.0)
                        if (surface == "lower" and dist_c <= 24.0) or (surface == "upper" and dist_c <= 18.0 and new_s <= 15.0):
                            pinned_ceil = True
                    known_w = self._patrol_upper_z if surface == "upper" else self._patrol_lower_z
                    if known_w is not None and abs(float(new_z) - float(known_w)) <= 14.0:
                        already_bracketed_known_wall = True
                if (
                    obj_k in ("10x", "40x")
                    and (not pump_now_busy)
                    and (not pinned_ceil)
                    and (not already_bracketed_known_wall)
                    and (res.get("found") is False or new_s < (1100.0 if obj_k == "10x" else 40.0))
                    and self._mode == "autonomous"
                ):
                    self._log("info", f"Patrol focus [{surface}]: widening visual search (+/-70 deg) to re-acquire sharp biological plane (was {new_s:.0f})")
                    res_w = self.quick_focus(span_deg=140.0, full_range=False)
                    if float(res_w.get("sharpness") or 0.0) > new_s:
                        res = res_w
                        new_z = res.get("z_deg")
                        new_s = float(res.get("sharpness") or 0.0)
                recover_z: Optional[float] = None
                recover_msg: Optional[str] = None
                with self._lock:
                    now_done = time.monotonic()
                    self._patrol_focus_pulled_here = True
                    self._patrol_surface_arrived_mono = now_done
                    self._last_patrol_step_mono = now_done
                    self._last_z_moving_mono = now_done
                    self._parked_bg_small = None
                    self._parked_bg_frames = 0
                    focus_locked = bool(new_z is not None and new_s >= min_anchor_sharp)
                    self._patrol_last_focus_ok = focus_locked
                    if focus_locked:
                        zf = float(new_z)
                        self._patrol_anchor_z = zf
                        cal_u = self.stage.get_calibration()
                        z_up_u = int(cal_u.get("z_up_sign", 1))
                        cg_u = getattr(self.stage, "z_crash_ceiling_deg", None) or cal_u.get("objectives", {}).get(obj_k, {}).get("z_ceiling_deg")
                        dist_ceil_u = (
                            ((float(cg_u) - zf) * (1.0 if z_up_u >= 0 else -1.0))
                            if cg_u is not None
                            else 999.0
                        )
                        # On 40x, Lower Floor (viewed through ~0.15 mm water) suffers spherical aberration (Sharp <= 800),
                        # while the diffraction-limited Upper Coverglass routinely hits Sharp >= 850-11,000.
                        # NEVER overwrite "lower" -> "upper" when we ALREADY know a verified Upper Coverglass sits
                        # >= 75 deg below zf (otherwise high headroom + a crisp Lower Floor diatom tricks Step 4 into
                        # adding +135 deg into solid slide glass!).
                        dir_up_u = 1.0 if z_up_u >= 0 else -1.0
                        known_above_upper = bool(
                            surface == "lower"
                            and self._patrol_upper_z is not None
                            and ((zf - float(self._patrol_upper_z)) * dir_up_u) >= 75.0
                        )
                        is_phys_upper = bool(
                            obj_k == "40x"
                            and (not known_above_upper)
                            and (
                                self._patrol_no_upper_below
                                or new_s >= 850.0
                                or (cg_u is not None and dist_ceil_u > 48.0 and new_s >= 700.0)
                            )
                        )
                        is_phys_lower = bool(
                            (not is_phys_upper)
                            and (not self._patrol_no_upper_below)
                            and obj_k == "40x"
                            and cg_u is not None
                            and dist_ceil_u <= 42.0
                            and self._patrol_upper_z is not None
                            and abs(zf - float(self._patrol_upper_z)) >= 80.0
                        )
                        if is_phys_upper:
                            eff_surf = "upper"
                            if surface == "lower":
                                self._patrol_active_surface = "upper"
                        elif is_phys_lower:
                            eff_surf = "lower"
                        else:
                            eff_surf = surface
                        if eff_surf == "upper":
                            self._patrol_upper_z = zf
                        else:
                            self._patrol_lower_z = zf
                            self._patrol_empty_lower_streak = 0
                            self._patrol_skip_empty_lower = False
                        if self._patrol_upper_z is not None and self._patrol_lower_z is not None:
                            sep_m = abs(self._patrol_lower_z - self._patrol_upper_z)
                            sep_lo_u, sep_hi_u = (112.0, 152.0) if obj_k == "40x" else (35.0, 170.0)
                            if sep_lo_u <= sep_m <= sep_hi_u:
                                self._patrol_channel_sep_deg = sep_m
                        # Self-calibrate live 10x-map -> 40x surface offset whenever visual focus locks cleanly
                        # so flexible coverglass bow after pumping never drags XY hops 45-55 deg off focus!
                        if obj_k == "40x" and self._patrol_current_hint_z10 is not None:
                            obs_bias = zf - float(self._patrol_current_hint_z10)
                            if eff_surf == "upper":
                                prev_b = self._patrol_hint_z_bias_upper
                                self._patrol_hint_z_bias_upper = (
                                    obs_bias if prev_b is None else (0.65 * obs_bias + 0.35 * prev_b)
                                )
                            else:
                                prev_b = self._patrol_hint_z_bias_lower
                                self._patrol_hint_z_bias_lower = (
                                    obs_bias if prev_b is None else (0.65 * obs_bias + 0.35 * prev_b)
                                )
                        if (
                            obj_k == "40x"
                            and eff_surf == "upper"
                            and getattr(self, "_patrol_current_hint_z_native", None) is not None
                            and new_s >= 250.0
                        ):
                            obs_nb = zf - float(self._patrol_current_hint_z_native)
                            prev_nb = getattr(self, "_patrol_hint_z_bias_native_upper", None)
                            self._patrol_hint_z_bias_native_upper = (
                                obs_nb if prev_nb is None else (0.65 * obs_nb + 0.35 * prev_nb)
                            )
                        self._high_mag_peak_scene_sharp = max(self._high_mag_peak_scene_sharp, new_s)
                        pos_fp = self.stage.get_positions_snapshot()
                        fx_p = pos_fp.get("X")
                        fy_p = pos_fp.get("Y")
                        if fx_p is not None and fy_p is not None:
                            self._patrol_sharp_pts.append((float(fx_p), float(fy_p)))
                            if len(self._patrol_sharp_pts) > 20:
                                self._patrol_sharp_pts = self._patrol_sharp_pts[-20:]
                            self._record_patrol_plane_point_locked(eff_surf, float(fx_p), float(fy_p), zf)
                            self._patrol_ceil_clip_streak = 0
                        if obj_k in ("40x", "100x") and new_s >= 1800.0:
                            self._pending_hotspot_snap = {
                                "surface": eff_surf,
                                "aoi": float((self._aoi_info or {}).get("score", 0.0)),
                                "sharp": float(new_s),
                                "x": float(fx_p or 0.0),
                                "y": float(fy_p or 0.0),
                                "z": zf,
                            }
                    elif obj_k == "40x" and new_s < 40.0 and new_z is not None:
                        cal_cc = self.stage.get_calibration()
                        z_up_cc = int(cal_cc.get("z_up_sign", 1))
                        cg_cc = getattr(self.stage, "z_crash_ceiling_deg", None) or cal_cc.get("objectives", {}).get(obj_k, {}).get("z_ceiling_deg")
                        if cg_cc is not None:
                            dist_cc = (float(cg_cc) - float(new_z)) * (1.0 if z_up_cc >= 0 else -1.0)
                            upper_dist_cc = (
                                (float(cg_cc) - float(self._patrol_upper_z)) * (1.0 if z_up_cc >= 0 else -1.0)
                                if self._patrol_upper_z is not None
                                else 0.0
                            )
                            if surface == "upper" and new_s < 15.0 and dist_cc >= 110.0 and self._patrol_lower_z is not None:
                                # Proved pure empty air 135 deg below current glass wall -> current wall IS the Upper Coverglass!
                                self._patrol_no_upper_below = True
                                self._patrol_upper_z = self._patrol_lower_z
                                self._patrol_lower_z = None
                                self._patrol_active_surface = "upper"
                                self._patrol_planes_checked_here = 1
                            elif (
                                surface == "lower"
                                and dist_cc < 35.0
                                and self._patrol_upper_z is not None
                                and upper_dist_cc >= 35.0
                            ):
                                self._patrol_empty_lower_streak += 1
                                self._patrol_active_surface = "upper"
                                self._patrol_planes_checked_here = 1
                                self._patrol_last_focus_ok = False
                                if dist_cc <= 28.0 or self._patrol_empty_lower_streak >= 2:
                                    self._patrol_skip_empty_lower = True
                                self._log(
                                    "info",
                                    f"40x lower probe empty near ceiling (dist={dist_cc:.1f}°, sharp={new_s:.0f}) while upper Z={self._patrol_upper_z:+.1f}° is healthy — reverting to upper plane & skipping lower flips",
                                )
                            elif surface == "lower" and new_s < 15.0 and dist_cc >= 35.0:
                                self._patrol_empty_lower_streak += 1
                                # If +135 deg above our assumed "upper" wall is solid glass/empty (sharp < 15 across
                                # +/-70 deg) AND we haven't ruled out a wall below yet, our assumed "upper" wall is
                                # actually the LOWER SLIDE FLOOR! Demote it to _patrol_lower_z and probe -125 deg
                                # below for the true diffraction-limited Upper Coverglass immediately!
                                if (
                                    self._patrol_upper_z is not None
                                    and (not self._patrol_no_upper_below)
                                    and self._patrol_empty_lower_streak == 1
                                ):
                                    dir_up_d = 1.0 if z_up_cc >= 0 else -1.0
                                    self._patrol_lower_z = float(self._patrol_upper_z)
                                    self._patrol_upper_z = round(self._patrol_lower_z - dir_up_d * 125.0, 1)
                                    self._patrol_active_surface = "lower"
                                    self._patrol_planes_checked_here = 0
                                    self._patrol_last_focus_ok = False
                                    self._patrol_anchor_z = self._patrol_lower_z
                                    self._log(
                                        "info",
                                        f"40x +135° probe empty (sharp={new_s:.0f}) — demoting Z={self._patrol_lower_z:+.1f}° to Lower Floor & searching {self._patrol_upper_z:+.1f}° for diffraction-limited Upper Coverglass!",
                                    )
                                elif self._patrol_empty_lower_streak >= 3:
                                    self._patrol_skip_empty_lower = True
                                    self._patrol_active_surface = "upper"
                                    self._patrol_planes_checked_here = 1
                                    self._log("info", "40x lower plane empty across 3 stops — locking patrol onto sharp primary plane until next flush")
                                elif self._patrol_lower_z is None and self._patrol_upper_z is not None:
                                    self._patrol_active_surface = "upper"
                                    self._patrol_planes_checked_here = 1
                            elif dist_cc <= 28.0:
                                pos_cc = self.stage.get_positions_snapshot()
                                cx_cc, cy_cc = pos_cc.get("X"), pos_cc.get("Y")
                                if cx_cc is not None and cy_cc is not None:
                                    self._patrol_ceil_clipped_pts.append((float(cx_cc), float(cy_cc)))
                                    if len(self._patrol_ceil_clipped_pts) > 24:
                                        self._patrol_ceil_clipped_pts = self._patrol_ceil_clipped_pts[-24:]
                                    self._patrol_ceil_clip_streak += 1
                                # If Upper Coverglass is already clipped above ceiling, Lower Floor (+135 deg) is unreachable too!
                                if surface == "upper" and dist_cc <= 22.0:
                                    self._patrol_planes_checked_here = 1
                                # Self-protection: if 8 consecutive clipped stops with ZERO sharp locks ever, OR 14
                                # consecutive ceiling-pinned clipped stops even after earlier locks (e.g. post-pump
                                # pressure relaxed back above ceiling), auto-pause patrol in observe mode so we
                                # never hammer the Z coupler against the crash ceiling all night!
                                if (self._patrol_ceil_clip_streak >= 8 and len(self._patrol_sharp_pts) == 0) or (
                                    self._patrol_ceil_clip_streak >= 14
                                ):
                                    self._mode = "observe"
                                    self._auto_state = "Z-CEILING PAUSED"
                                    self._log(
                                        "warn",
                                        f"40x Z headroom exhausted against crash ceiling ({self._patrol_ceil_clip_streak} consecutive clipped stops) — pausing patrol in observe mode to prevent further Z-coupler slip. Inspect 40x lens clearance and re-set Z Max.",
                                    )
                    elif obj_k == "10x" and new_s < 120.0:
                        cal_10 = self.stage.get_calibration()
                        parf_10 = (cal_10.get("objectives") or {}).get("10x", {}).get("parfocal_z_deg")
                        if surface == "lower":
                            self._patrol_empty_lower_streak += 1
                            self._patrol_active_surface = "upper"
                            self._patrol_planes_checked_here = 1
                            self._patrol_last_focus_ok = False
                            if self._patrol_upper_z is not None:
                                recover_z = float(self._patrol_upper_z)
                            elif parf_10 is not None:
                                recover_z = float(parf_10)
                            if self._patrol_empty_lower_streak >= 2:
                                self._patrol_skip_empty_lower = True
                                recover_msg = "10x lower plane empty across 2 stops — locking patrol onto sharp primary plane until next flush"
                        elif surface == "upper" and new_s < 80.0 and parf_10 is not None and new_z is not None:
                            if abs(float(new_z) - float(parf_10)) > 65.0:
                                recover_z = float(parf_10)
                                self._patrol_anchor_z = recover_z
                                recover_msg = f"10x patrol drifted >65° off parfocal Z — returning to memorized focal plane ({recover_z:+.1f}°)"
                    self.tracker.reset()
                self._log(
                    "ok" if new_s >= min_anchor_sharp else "info",
                    f"Patrol focus [{surface}]: Z={float(new_z or 0.0):+.1f}° (sharp={new_s:.0f})",
                )
                if recover_msg:
                    self._log("info", recover_msg)
                if recover_z is not None:
                    try:
                        lo_r, hi_r, _ro = self._resolve_z_sweep_bounds()
                        rz_clamped = float(max(lo_r + 4.0, min(hi_r - 8.0, float(recover_z))))
                        if abs(rz_clamped - float(new_z or rz_clamped)) > 2.0:
                            self.stage.move_abs("Z", rz_clamped)
                            with self._lock:
                                self._patrol_anchor_z = rz_clamped
                                self._last_z_moving_mono = time.monotonic()
                    except Exception:
                        pass
            except Exception as exc:
                with self._lock:
                    now_done = time.monotonic()
                    self._patrol_focus_pulled_here = True
                    self._patrol_surface_arrived_mono = now_done
                    self._last_patrol_step_mono = now_done
                self._log("warn", f"Patrol focus [{surface}] skipped: {exc}")
            finally:
                with self._lock:
                    self._patrol_pull_inflight = False

        threading.Thread(target=_worker_pull, name=f"autoscope-patrol-focus-{surface}", daemon=True).start()

    def _maybe_rezero_z_ceiling_from_bio_tracks(
        self,
        *,
        tracks: list[TrackedMicrobe],
        obj_name: str,
        um_per_px: float,
        now_mono: float,
        xy_moving: bool,
        z_moving: bool,
        pump_running: bool,
        on_frosted_diffuser: bool,
    ) -> Optional[dict]:
        """Verify that the current focal plane holds confirmed living motile organisms (never air-side
        coverglass scratches or static glass dust!) and proactively re-anchor Z ceiling margin."""
        if xy_moving or z_moving or pump_running or on_frosted_diffuser:
            return None
        if now_mono < self._post_pump_settle_until:
            return None
        stage_quiet_s = now_mono - max(self._last_xy_moving_mono, self._last_z_moving_mono)
        if stage_quiet_s < 1.5:
            return None

        is_hm = str(obj_name or "").strip().lower() in ("40x", "100x")
        min_f = 450.0 if is_hm else 180.0
        min_disp = 10.0 if is_hm else 22.0
        min_spd = 6.0

        bio_tracks = [
            t
            for t in tracks
            if (not bool(getattr(t, "is_static_bg", False)))
            and int(getattr(t, "misses", 1)) == 0
            and int(getattr(t, "hits", 0)) >= 10
            and bool(getattr(t, "rel_disp_valid", False))
            and float(getattr(t, "focus_score", 0.0)) >= min_f
            and (float(getattr(t, "speed_px_s", 0.0)) * float(um_per_px)) >= min_spd
            and (float(getattr(t, "net_disp_px", 0.0)) * float(um_per_px)) >= min_disp
        ]
        if not bio_tracks:
            return None

        self._last_bio_rezero_check_mono = now_mono
        z_live = self.stage.get_positions_snapshot().get("Z")
        if z_live is None:
            return None
        z_f = float(z_live)
        cal_rz = self.stage.get_calibration()
        z_up_rz = int(cal_rz.get("z_up_sign", 1))
        dir_up = 1.0 if z_up_rz >= 0 else -1.0

        eff_surf = str(self._patrol_active_surface or "upper").strip().lower()
        if is_hm and self._patrol_upper_z is not None and ((z_f - float(self._patrol_upper_z)) * dir_up) >= 85.0:
            eff_surf = "lower"

        top_t = max(bio_tracks, key=lambda t: float(getattr(t, "focus_score", 0.0)))
        top_f = float(getattr(top_t, "focus_score", 0.0))
        top_v = float(getattr(top_t, "speed_px_s", 0.0)) * float(um_per_px)
        res = self.stage.proactive_rezero_z_ceiling(
            z_f,
            surface=eff_surf,
            reason=f"{len(bio_tracks)} living track(s) F={top_f:.0f} V={top_v:.0f}um/s",
        )
        if isinstance(res, dict) and res.get("adjusted"):
            self._last_bio_rezero_shift_mono = now_mono
            self._log(
                "ok",
                f"Proactive bio-plane Z ceiling shift [{eff_surf}]: {res['old_ceiling_deg']:+.1f}° -> {res['new_ceiling_deg']:+.1f}° ({res['delta_deg']:+.1f}°, {len(bio_tracks)} living microbe(s))",
            )
        return res

    def _record_patrol_plane_point_locked(self, surface: str, x_deg: float, y_deg: float, z_deg: float) -> None:
        """Append a verified sharp (X, Y, Z) lock to the rolling 2D tilt-plane buffer for `surface`."""
        buf = self._patrol_upper_plane_pts if surface == "upper" else self._patrol_lower_plane_pts
        buf.append((float(x_deg), float(y_deg), float(z_deg)))
        if len(buf) > 20:
            del buf[:-20]

    def _predict_patrol_surface_z_locked(
        self, tx: Optional[float], ty: Optional[float], surface: str
    ) -> Optional[float]:
        """Predict local tilted coverglass/floor Z at (tx, ty) using exponentially weighted ridge least-squares.

        Automatically tracks both slide tilt and slow coverglass flex/drift without wild extrapolation,
        letting 40x XY hops land directly inside the focal depth in ONE low-torque move (cutting Z reversals ~90%).
        """
        if tx is None or ty is None:
            return None
        buf = self._patrol_upper_plane_pts if surface == "upper" else self._patrol_lower_plane_pts
        if len(buf) < 3:
            return None
        n = len(buf)
        ws = np.array([0.85 ** (n - 1 - i) for i in range(n)], dtype=np.float64)
        xs = np.array([p[0] for p in buf], dtype=np.float64)
        ys = np.array([p[1] for p in buf], dtype=np.float64)
        zs = np.array([p[2] for p in buf], dtype=np.float64)
        w_sum = float(np.sum(ws))
        if w_sum <= 1e-6:
            return None
        xm = float(np.sum(ws * xs) / w_sum)
        ym = float(np.sum(ws * ys) / w_sum)
        zm = float(np.sum(ws * zs) / w_sum)
        dx = xs - xm
        dy = ys - ym
        dz = zs - zm
        # 2x2 ridge-regularized normal equations for slope (a, b) around (xm, ym, zm)
        ridge = 12.0
        sxx = float(np.sum(ws * dx * dx)) + ridge
        syy = float(np.sum(ws * dy * dy)) + ridge
        sxy = float(np.sum(ws * dx * dy))
        sxz = float(np.sum(ws * dx * dz))
        syz = float(np.sum(ws * dy * dz))
        det = sxx * syy - sxy * sxy
        if abs(det) < 1e-6:
            return None
        a = float(np.clip((syy * sxz - sxy * syz) / det, -2.5, 2.5))
        b = float(np.clip((-sxy * sxz + sxx * syz) / det, -2.5, 2.5))
        pred = zm + a * (float(tx) - xm) + b * (float(ty) - ym)
        last_z = float(buf[-1][2])
        pred = max(last_z - 28.0, min(last_z + 28.0, pred))
        return round(pred, 1)

    def _is_xy_ceiling_clipped(self, tx: Optional[float], ty: Optional[float]) -> bool:
        """Dynamically identify tilted XY quadrants where 40x Upper Coverglass sits past z_crash_ceiling_deg.

        Learns a scale-normalized 2D separating hyperplane online from verified sharp XY locks
        (`_patrol_sharp_pts`) vs ceiling-pinned bokeh failures (`_patrol_ceil_clipped_pts`), handling
        X-tilted, Y-tilted, and diagonally tilted slides without hardcoding tilt direction.
        """
        if tx is None or ty is None:
            return False
        if len(self._patrol_ceil_clipped_pts) < 2 or len(self._patrol_sharp_pts) < 1:
            return False
        sx_lo, sx_hi, sy_lo, sy_hi = getattr(self, "_patrol_xy_bounds", (None, None, None, None))
        x_span = max(20.0, float(sx_hi - sx_lo)) if (sx_lo is not None and sx_hi is not None and sx_hi > sx_lo) else 80.0
        y_span = max(20.0, float(sy_hi - sy_lo)) if (sy_lo is not None and sy_hi is not None and sy_hi > sy_lo) else 80.0

        sharp_n = [(p[0] / x_span, p[1] / y_span) for p in self._patrol_sharp_pts]
        clip_n = [(p[0] / x_span, p[1] / y_span) for p in self._patrol_ceil_clipped_pts]
        sx = sum(p[0] for p in sharp_n) / float(len(sharp_n))
        sy = sum(p[1] for p in sharp_n) / float(len(sharp_n))
        cx = sum(p[0] for p in clip_n) / float(len(clip_n))
        cy = sum(p[1] for p in clip_n) / float(len(clip_n))
        vx, vy = cx - sx, cy - sy
        vn = math.hypot(vx, vy)
        if vn < 0.05:
            return False

        # Compute clean normalized gap along each axis so an asymmetric Y sample doesn't skew an X-tilted slide
        x_gap = (min(p[0] for p in clip_n) - max(p[0] for p in sharp_n)) if vx >= 0 else (min(p[0] for p in sharp_n) - max(p[0] for p in clip_n))
        y_gap = (min(p[1] for p in clip_n) - max(p[1] for p in sharp_n)) if vy >= 0 else (min(p[1] for p in sharp_n) - max(p[1] for p in clip_n))
        if x_gap > 0.08 and x_gap >= max(0.0, y_gap) * 1.30:
            ux, uy = (1.0 if vx >= 0 else -1.0), 0.0
        elif y_gap > 0.08 and y_gap >= max(0.0, x_gap) * 1.30:
            ux, uy = 0.0, (1.0 if vy >= 0 else -1.0)
        else:
            ux, uy = vx / vn, vy / vn

        max_sharp_p = max(p[0] * ux + p[1] * uy for p in sharp_n)
        min_clip_p = min(p[0] * ux + p[1] * uy for p in clip_n)
        if min_clip_p > max_sharp_p:
            boundary = 0.5 * (max_sharp_p + min_clip_p)
        else:
            boundary = max(max_sharp_p + 0.04, min_clip_p)
        return ((float(tx) / x_span) * ux + (float(ty) / y_span) * uy) >= boundary

    def _step_autonomous_patrol_locked(
        self,
        now_mono: float,
        xy_moving: bool = False,
        z_moving: bool = False,
        frame_sharpness: float = 0.0,
    ) -> Optional[tuple[Any, Any, Any]]:
        """Advance local-first dual-plane (Upper + Lower) focus-pulling patrol, post-pump search, or replenish.

        CRITICAL SAFETY & FOCUS DISCIPLINE:
        - NEVER moves while recording, focusing, or moving XY/Z.
        - On arrival at EVERY XY waypoint AND after switching Upper <-> Lower wall, pulls sharp bounded local
          focus BEFORE observing or Habitat-Camping so tilted slides never waste time staring at bokeh!
        - Serpentine Z order (`Upper -> Lower -> hop XY -> Lower -> Upper -> hop XY`) checks BOTH channel
          walls at every XY stop while cutting Z travel in half!
        """
        # Pause patrol during pumping or post-pump turbulence settle
        if self.relay.get_status().get("running"):
            self._auto_state = "REPLENISH"
            return None
        if now_mono < self._post_pump_settle_until:
            self._auto_state = "SETTLE"
            return None

        self._auto_state = "POST-PUMP SEARCH" if self._post_pump_search_active else "PATROL"
        # Check idle replenish trigger (fires after 22 min without a real saved clip or target activity;
        # relay enforces hardware <= 10.0s & <= 3 clears/hr safety limits automatically!)
        quiet_since_clip = now_mono - float(getattr(self, "_last_clip_saved_mono", self._last_target_seen_mono))
        quiet_since_target = now_mono - self._last_target_seen_mono
        if (
            max(quiet_since_clip, quiet_since_target) >= self._idle_flush_timeout_s
            and self.relay.get_status().get("connected")
            and not self.relay.get_status().get("running")
        ):
            self._auto_state = "REPLENISH"
            self._last_target_seen_mono = now_mono
            self._last_clip_saved_mono = now_mono
            try:
                safe_flush_s = max(0.5, min(9.5, float(self._flush_duration_s)))
                self.relay.start_slide_clear(safe_flush_s)
                self._log("ok", f"Autonomous replenish: pumped {safe_flush_s:.1f}s fresh lake water (quiet={quiet_since_clip/60.0:.0f}m)")
            except Exception as exc:
                self._log("warn", f"Autonomous replenish skipped: {exc}")
            return None

        if not self.stage.get_status().get("connected") or not self._patrol_waypoints:
            return None
        # NEVER move XY/Z patrol while an active recording or focus pull is rolling
        if self.recorder.is_recording:
            return None
        if self._focus_busy or self._patrol_pull_inflight:
            self._auto_state = f"FOCUS-{self._patrol_active_surface.upper()}"
            return None
        # Wait for any active patrol or pursuit glide to complete cleanly before focusing or counting dwell!
        if xy_moving or z_moving:
            return None

        cal = self.stage.get_calibration()
        obj_name = str(cal.get("active_objective", "10x")).strip().lower()
        m_zstrat = str(self._mission.get("z_strategy", "dive_oof"))

        # STEP 1: Actively visually assess scene sharpness right after settling on a new XY stop or opposite surface!
        # If 40x/100x arrived ALREADY razor-sharp (frame_sharpness >= 650 on same surface), accept directly without
        # running a redundant -Z/+Z backlash preload reversal (eliminates cumulative Z-coupler slip & live bokeh flash!).
        # Whenever soft (<650) or after flipping Upper <-> Lower, ALWAYS pull active visual quick_focus!
        if (not self._patrol_focus_pulled_here) and (m_zstrat != "hold_plane"):
            settled_for_pull = max(self._last_patrol_step_mono, self._last_xy_moving_mono, self._last_z_moving_mono)
            if (now_mono - settled_for_pull) < 0.35:
                self._auto_state = f"SETTLE-{self._patrol_active_surface.upper()}"
                return None
            if obj_name in ("40x", "100x") and self._patrol_planes_checked_here == 0 and frame_sharpness >= 320.0:
                self._patrol_focus_pulled_here = True
                self._patrol_last_focus_ok = True
                self._patrol_surface_arrived_mono = now_mono
                self._last_patrol_step_mono = now_mono
                pos_zs = self.stage.get_positions_snapshot()
                z_cur_s = pos_zs.get("Z")
                x_cur_s, y_cur_s = pos_zs.get("X"), pos_zs.get("Y")
                if x_cur_s is not None and y_cur_s is not None:
                    self._patrol_sharp_pts.append((float(x_cur_s), float(y_cur_s)))
                    if len(self._patrol_sharp_pts) > 20:
                        self._patrol_sharp_pts = self._patrol_sharp_pts[-20:]
                    if z_cur_s is not None:
                        self._record_patrol_plane_point_locked(
                            self._patrol_active_surface, float(x_cur_s), float(y_cur_s), float(z_cur_s)
                        )
                    self._patrol_ceil_clip_streak = 0
                if z_cur_s is not None:
                    self._patrol_anchor_z = float(z_cur_s)
                    if self._patrol_active_surface == "upper":
                        self._patrol_upper_z = float(z_cur_s)
                    else:
                        self._patrol_lower_z = float(z_cur_s)
            else:
                self._auto_state = f"FOCUS-{self._patrol_active_surface.upper()}"
                return ("FOCUS_PULL", self._patrol_active_surface, obj_name)

        # STEP 2: HABITAT WATCH / AOI CAMP MODE (`camp_xy=True`):
        # Lock XY dead-still on a genuinely FOCUSED rich habitat (never camp on a blurry bokeh shadow!).
        camp_xy_mode = bool(self._mission.get("camp_xy", False))
        sup_now = self._frame_metrics.get("suppressed")
        min_camp_sharp = 320.0 if obj_name in ("40x", "100x") else (220.0 if obj_name == "10x" else 60.0)
        if camp_xy_mode and (not self._camp_completed_here) and sup_now not in ("MENISCUS", "DIFFUSER") and now_mono >= self._camp_cooldown_until:
            aoi = self._aoi_info or {}
            already_camped = self._camp_started_mono > 0.0
            sharp_enough_to_camp = (frame_sharpness >= min_camp_sharp) or (int(aoi.get("active_n", 0)) >= 1)
            # Only camp 20-95s on genuine structured biological habitats (AOI rich floc/colony, live movers,
            # or dramatic arrivals) — never stall 20s staring at sparse static glass dust (AOI=0, active=0)!
            is_rich = already_camped or (
                sharp_enough_to_camp and (
                    bool(aoi.get("is_rich", False))
                    or bool(self._dramatic_event.get("active", False))
                )
            )
            if is_rich:
                self._auto_state = f"HABITAT-{self._patrol_active_surface.upper()}"
                if not already_camped:
                    self._camp_started_mono = now_mono
                    self._camp_last_z_step_mono = now_mono
                    self._camp_last_activity_mono = now_mono
                    self._camp_plane_idx = 0
                    pos_hc = self.stage.get_positions_snapshot()
                    hx = float(pos_hc.get("X") or 0.0)
                    hy = float(pos_hc.get("Y") or 0.0)
                    hz = float(pos_hc.get("Z") or 0.0)
                    if obj_name in ("40x", "100x") and (
                        (float(aoi.get("score", 0.0)) >= 18.0 and float(frame_sharpness) >= 700.0)
                        or float(frame_sharpness) >= 2200.0
                        or int(aoi.get("active_n", 0)) >= 1
                    ):
                        self._pending_hotspot_snap = {
                            "surface": self._patrol_active_surface,
                            "aoi": float(aoi.get("score", 0.0)),
                            "sharp": float(frame_sharpness),
                            "x": hx,
                            "y": hy,
                            "z": hz,
                        }
                    self._log(
                        "ok",
                        f"Habitat Camp [{self._patrol_active_surface}] locked (AOI={aoi.get('score',0):.0f}, sharp={frame_sharpness:.0f}, active={aoi.get('active_n',0)}, X={hx:+.1f}, Y={hy:+.1f}, Z={hz:+.1f})",
                    )
                if (
                    already_camped
                    and obj_name == "10x"
                    and frame_sharpness < 140.0
                    and int(aoi.get("active_n", 0)) == 0
                    and (now_mono - max(self._camp_started_mono, self._camp_last_z_step_mono)) >= 3.5
                ):
                    self._camp_started_mono = 0.0
                    self._camp_completed_here = False
                    self._camp_plane_idx = 0
                    self._patrol_focus_pulled_here = False
                    self._camp_cooldown_until = now_mono + 2.0
                    self._log("info", f"Habitat Camp [10x] bailed on blurry plane (sharp={frame_sharpness:.0f}) -> re-focusing")
                    return None
                camp_age = now_mono - self._camp_started_mono
                quiet_age = now_mono - max(self._camp_started_mono, self._camp_last_activity_mono)
                has_seen_mover = self._camp_last_mover_mono >= self._camp_started_mono
                # Stay parked up to 60s on a genuinely teeming living oasis, or 20s on a razor-sharp 40x habitat
                max_camp_s = 60.0 if has_seen_mover else (20.0 if obj_name in ("40x", "100x") else 16.0)
                max_quiet_s = 22.0 if has_seen_mover else (20.0 if obj_name in ("40x", "100x") else 16.0)
                if camp_age < max_camp_s and (quiet_age < max_quiet_s or (has_seen_mover and self._camp_plane_idx < 4)):
                    z_strat = str(self._mission.get("z_strategy", "habitat_planes"))
                    no_recent_mover = (now_mono - self._camp_last_mover_mono) >= 6.0
                    # On 40x/100x and sharp 10x planes, NEVER detune a sharp locked focal plane by stepping off-peak!
                    if obj_name in ("40x", "100x"):
                        hm_hold_thr = 250.0 if self._patrol_active_surface == "lower" else 450.0
                        hold_sharp_hm = bool(frame_sharpness >= hm_hold_thr)
                    elif obj_name == "10x":
                        hold_sharp_hm = bool(frame_sharpness >= 900.0)
                    else:
                        hold_sharp_hm = False
                    if (not hold_sharp_hm) and z_strat in ("habitat_planes", "cycle_planes") and no_recent_mover and (now_mono - self._camp_last_z_step_mono) >= 7.8:
                        anchor_z = self._patrol_anchor_z
                        if anchor_z is None:
                            anchor_z = self.stage.get_positions_snapshot().get("Z")
                            if anchor_z is not None:
                                self._patrol_anchor_z = float(anchor_z)
                        if anchor_z is not None:
                            offsets = {
                                "4x": (0.0, -18.0, 18.0, 32.0),
                                "10x": (0.0, -8.0, 8.0, 14.0),
                                "40x": (0.0, -2.5, 2.5, 4.5),
                                "100x": (0.0, -1.5, 1.5, 2.5),
                            }.get(obj_name, (0.0, -8.0, 8.0, 14.0))
                            self._camp_plane_idx += 1
                            off_z = offsets[self._camp_plane_idx % len(offsets)]
                            tz_camp = round(float(anchor_z) + off_z, 1)
                            self._camp_last_z_step_mono = now_mono
                            self._last_z_moving_mono = now_mono
                            self._parked_bg_small = None
                            self._parked_bg_frames = 0
                            self.tracker.reset()
                            self._log("info", f"Habitat fine-focus plane {self._camp_plane_idx % len(offsets) + 1}/4 -> Z={tz_camp:.1f} deg ({off_z:+.1f} deg)")
                            return (None, None, tz_camp)
                    return None
                self._camp_started_mono = 0.0
                self._camp_completed_here = True
                self._camp_cooldown_until = now_mono + 2.5
                self._camp_plane_idx = 0
                self._log("info", f"Habitat Camp [{self._patrol_active_surface}] complete ({camp_age:.0f}s)")
            else:
                self._camp_started_mono = 0.0
                self._camp_plane_idx = 0

        # STEP 3: Dwell cleanly on the freshly focused surface (investigating any large OOF macro shadow in Z first!)
        pace = str(self._mission.get("search_pace", "balanced"))
        pace_mult = 0.70 if pace == "rapid" else (1.55 if pace == "linger" else 1.0)
        settled_since = max(self._last_patrol_step_mono, self._last_xy_moving_mono, self._patrol_surface_arrived_mono)
        if (
            obj_name in ("40x", "100x")
            and m_zstrat != "hold_plane"
            and (not self._patrol_shadow_probed_here)
            and sup_now not in ("MENISCUS", "DIFFUSER")
            and bool((self._oof_shadow_info or {}).get("detected"))
            and (self._oof_shadow_info or {}).get("bbox") is not None
            and (now_mono - settled_since) >= 0.9
        ):
            self._patrol_shadow_probed_here = True
            self._auto_state = "SHADOW-Z-DIVE"
            return ("SHADOW_DIVE", self._oof_shadow_info["bbox"], obj_name)
        if sup_now in ("MENISCUS", "DIFFUSER"):
            dwell_s = 1.5
        elif camp_xy_mode:
            if self._camp_completed_here:
                dwell_s = 0.5
            elif obj_name in ("40x", "100x") and frame_sharpness >= 400.0:
                dwell_s = 7.0 * pace_mult
            else:
                dwell_s = 3.5
        elif str(self._mission.get("preset") or "") == "macro_40x" and obj_name in ("40x", "100x"):
            # In 40x Macro Close-Up mode, dwell 11s on razor-sharp rich biofilm/diatom oases so fast
            # 10x-class swimmers actually cross the narrow 325 um FOV, while hopping fast (3.5s) off barren water!
            aoi_m = self._aoi_info or {}
            is_sharp_oasis = (frame_sharpness >= 450.0) and (
                bool(aoi_m.get("is_rich", False)) or float(aoi_m.get("score", 0.0)) >= 14.0 or frame_sharpness >= 850.0
            )
            dwell_s = (11.0 if is_sharp_oasis else 3.5) * pace_mult
        elif not self._tracks:
            dwell_s = (3.2 if self._post_pump_search_active else 4.2) * pace_mult
        else:
            dwell_s = (4.5 if self._post_pump_search_active else 6.0) * pace_mult
        if (now_mono - settled_since) < dwell_s:
            return None

        # STEP 4: Before leaving this XY stop, check the OPPOSITE channel surface (Upper <-> Lower)
        # and pull sharp focus there too! (Serpentine Z: Upper->Lower->hop->Lower->Upper->hop)
        skip_40x_lower_macro = bool(
            obj_name == "40x"
            and str(self._mission.get("preset") or "") == "macro_40x"
            and self._patrol_active_surface == "upper"
        )
        if m_zstrat != "hold_plane" and self._patrol_planes_checked_here == 0 and (not skip_40x_lower_macro):
            cur_z_now = self.stage.get_positions_snapshot().get("Z")
            next_surface = "lower" if self._patrol_active_surface == "upper" else "upper"
            if (not self._patrol_last_focus_ok) and self._patrol_active_surface == "lower" and self._patrol_lower_z is not None:
                cur_z_now = float(self._patrol_lower_z)
            if cur_z_now is not None:
                tz_opp = self._compute_opposite_surface_z(
                    float(cur_z_now),
                    next_surface,
                    obj_name,
                    cur_focus_ok=bool(self._patrol_last_focus_ok),
                )
                if tz_opp is not None:
                    self._patrol_active_surface = next_surface
                    self._patrol_planes_checked_here = 1
                    self._patrol_focus_pulled_here = False
                    self._last_patrol_step_mono = now_mono
                    self._last_z_moving_mono = now_mono
                    self._parked_bg_small = None
                    self._parked_bg_frames = 0
                    self._camp_started_mono = 0.0
                    self._camp_completed_here = False
                    self._camp_plane_idx = 0
                    self.tracker.reset()
                    self._log(
                        "info",
                        f"Patrol checking {next_surface} plane at same XY -> Z={tz_opp:+.1f}°",
                    )
                    return (None, None, tz_opp)

        # STEP 5: Both Upper & Lower planes checked here -> advance to next XY waypoint (stay on current surface!)
        self._patrol_planes_checked_here = 0
        self._patrol_focus_pulled_here = False
        self._patrol_shadow_probed_here = False
        self._last_patrol_step_mono = now_mono
        self._parked_bg_small = None
        self._parked_bg_frames = 0
        self._camp_started_mono = 0.0
        self._camp_completed_here = False
        self._camp_plane_idx = 0
        n_wp = len(self._patrol_waypoints)
        sx_lo, sx_hi, sy_lo, sy_hi = getattr(self, "_patrol_xy_bounds", (None, None, None, None))
        chosen = None
        for _probe_k in range(max(1, n_wp)):
            step_i = self._patrol_idx
            lap_num = step_i // max(1, n_wp)
            tx_raw, ty_raw = self._patrol_waypoints[step_i % n_wp]
            tx, ty = tx_raw, ty_raw
            # On 40x/100x, apply deterministic Golden-Angle multi-lap offset on lap >= 1 (strictly clamped
            # inside the 15%-inset safe XY bounds) so overnight runs explore 1,000+ fresh 40x fields of view
            # instead of repeating the exact same 60 static glass windows every lap!
            if lap_num >= 1 and obj_name in ("40x", "100x") and tx is not None and ty is not None:
                ang = float(lap_num) * 2.399963229728653  # Golden angle (~137.508 deg)
                rad_x = min(14.0, 2.8 * math.sqrt(float(lap_num)))
                rad_y = min(22.0, 4.2 * math.sqrt(float(lap_num)))
                ox = round(rad_x * math.cos(ang), 2)
                oy = round(rad_y * math.sin(ang), 2)
                cand_x = float(tx) + ox
                cand_y = float(ty) + oy
                if sx_lo is not None and sx_hi is not None:
                    cand_x = max(float(sx_lo), min(float(sx_hi), cand_x))
                if sy_lo is not None and sy_hi is not None:
                    cand_y = max(float(sy_lo), min(float(sy_hi), cand_y))
                tx, ty = round(cand_x, 2), round(cand_y, 2)
            self._patrol_idx += 1
            if obj_name == "40x" and self._is_xy_ceiling_clipped(tx, ty):
                continue
            chosen = (step_i, tx_raw, ty_raw, tx, ty)
            break
        if chosen is None:
            step_i = self._patrol_idx - 1
            tx_raw, ty_raw = self._patrol_waypoints[step_i % n_wp]
            if self._patrol_sharp_pts:
                sx_c = sum(p[0] for p in self._patrol_sharp_pts) / float(len(self._patrol_sharp_pts))
                sy_c = sum(p[1] for p in self._patrol_sharp_pts) / float(len(self._patrol_sharp_pts))
                ang_fb = float(step_i) * 2.399963229728653
                cand_x = sx_c + 4.0 * math.cos(ang_fb)
                cand_y = sy_c + 6.0 * math.sin(ang_fb)
                if sx_lo is not None and sx_hi is not None:
                    cand_x = max(float(sx_lo), min(float(sx_hi), cand_x))
                if sy_lo is not None and sy_hi is not None:
                    cand_y = max(float(sy_lo), min(float(sy_hi), cand_y))
                tx, ty = round(cand_x, 2), round(cand_y, 2)
            else:
                tx, ty = tx_raw, ty_raw
        else:
            step_i, tx_raw, ty_raw, tx, ty = chosen

        # Keep Z right on our current surface anchor (upper or lower) so serpentine XY hops arrive close to focus
        tz: Optional[float] = None
        try:
            band = cal["objectives"][cal["active_objective"]].get("focus_band_deg")
            if m_zstrat == "cycle_planes" and len(self._focus_peaks) >= 2:
                active_pks = [p for p in self._focus_peaks if float(p.get("sharpness", 0.0)) >= 40.0][:4]
                if active_pks:
                    tz = round(float(active_pks[step_i % len(active_pks)]["z_deg"]), 1)
            elif m_zstrat == "full_band" and isinstance(band, list) and len(band) == 2 and band[1] > band[0] + 10.0:
                fracs = (0.15, 0.35, 0.55, 0.75, 0.90)
                tz = round(band[0] + fracs[step_i % len(fracs)] * (band[1] - band[0]), 1)
            elif m_zstrat != "hold_plane":
                # Live-anchored surface Z pre-aim: ALWAYS anchor to our live visually-locked glass surface
                # (never jump 45-55 deg off the bowed coverglass using a stale pre-pump static 10x offset!).
                hint_z10 = self._patrol_waypoint_z_hints.get((tx_raw, ty_raw)) if (tx_raw is not None and ty_raw is not None) else None
                hint_is_native = bool((tx_raw, ty_raw) in getattr(self, "_patrol_waypoint_z_hint_native", set()))
                self._patrol_current_hint_z10 = None if hint_is_native else (float(hint_z10) if hint_z10 is not None else None)
                self._patrol_current_hint_z_native = float(hint_z10) if (hint_is_native and hint_z10 is not None) else None
                if (
                    obj_name == "40x"
                    and self._patrol_active_surface == "lower"
                    and self._patrol_lower_z is None
                    and self._patrol_upper_z is not None
                ):
                    self._patrol_active_surface = "upper"
                surf_anchor = self._patrol_upper_z if self._patrol_active_surface == "upper" else self._patrol_lower_z
                live_bias = (
                    self._patrol_hint_z_bias_upper
                    if self._patrol_active_surface == "upper"
                    else self._patrol_hint_z_bias_lower
                )
                cur_z_p = self.stage.get_positions_snapshot().get("Z")
                plane_z = (
                    self._predict_patrol_surface_z_locked(tx, ty, self._patrol_active_surface)
                    if obj_name in ("40x", "100x")
                    else None
                )
                if hint_z10 is not None and hint_is_native and obj_name in ("40x", "100x") and self._patrol_active_surface == "upper":
                    native_bias = getattr(self, "_patrol_hint_z_bias_native_upper", None)
                    if native_bias is not None:
                        cand_zn = float(hint_z10) + float(native_bias)
                        if surf_anchor is not None:
                            cand_zn = max(float(surf_anchor) - 15.0, min(float(surf_anchor) + 15.0, cand_zn))
                    elif surf_anchor is not None and abs(float(hint_z10) - float(surf_anchor)) > 14.0:
                        cand_zn = float(plane_z) if plane_z is not None else float(surf_anchor)
                    else:
                        cand_zn = float(hint_z10)
                        if surf_anchor is not None:
                            cand_zn = max(float(surf_anchor) - 15.0, min(float(surf_anchor) + 15.0, cand_zn))
                    try:
                        lo_m, hi_m, _ = self._resolve_z_sweep_bounds()
                        cg_m = getattr(self.stage, "z_crash_ceiling_deg", None) or cal["objectives"][obj_name].get("z_ceiling_deg")
                        z_up_m = int(cal.get("z_up_sign", 1))
                        hi_safe_m = min(hi_m - 6.0, float(cg_m) - 8.0) if (z_up_m >= 0 and cg_m is not None) else (hi_m - 6.0)
                        tz = round(max(lo_m + 6.0, min(hi_safe_m, cand_zn)), 1)
                    except Exception:
                        tz = None
                elif hint_z10 is not None and (not hint_is_native) and obj_name == "40x" and live_bias is not None:
                    cand_zm = float(hint_z10) + float(live_bias)
                    if surf_anchor is not None:
                        cand_zm = max(float(surf_anchor) - 28.0, min(float(surf_anchor) + 28.0, cand_zm))
                    try:
                        lo_m, hi_m, _ = self._resolve_z_sweep_bounds()
                        cg_m = getattr(self.stage, "z_crash_ceiling_deg", None) or cal["objectives"][obj_name].get("z_ceiling_deg")
                        z_up_m = int(cal.get("z_up_sign", 1))
                        hi_safe_m = min(hi_m - 6.0, float(cg_m) - 18.0) if (z_up_m >= 0 and cg_m is not None) else (hi_m - 6.0)
                        tz = round(max(lo_m + 6.0, min(hi_safe_m, cand_zm)), 1)
                    except Exception:
                        tz = None
                elif plane_z is not None:
                    try:
                        lo_m, hi_m, _ = self._resolve_z_sweep_bounds()
                        cg_m = getattr(self.stage, "z_crash_ceiling_deg", None) or cal["objectives"][obj_name].get("z_ceiling_deg")
                        z_up_m = int(cal.get("z_up_sign", 1))
                        hi_safe_m = min(hi_m - 6.0, float(cg_m) - 8.0) if (z_up_m >= 0 and cg_m is not None) else (hi_m - 6.0)
                        cand_p = round(max(lo_m + 6.0, min(hi_safe_m, float(plane_z))), 1)
                        if cur_z_p is None or abs(float(cur_z_p) - cand_p) >= 1.2:
                            tz = cand_p
                    except Exception:
                        tz = None
                elif surf_anchor is not None and cur_z_p is not None and abs(float(cur_z_p) - float(surf_anchor)) >= 2.0:
                    tz = round(float(surf_anchor), 1)
        except Exception:
            tz = None
        return (tx, ty, tz)

    def _score_area_of_interest(
        self,
        bgr: np.ndarray,
        motile_tracks: list[TrackedMicrobe],
        sharp_tracks: list[TrackedMicrobe],
        um_per_px: float,
        suppressed: str,
    ) -> dict:
        """Score whether the current FOV is a rich pond-water Area of Interest (large focused debris habitat or high activity)."""
        if suppressed in ("MENISCUS", "DIFFUSER", "FOCUS/ZOOM", "EXPOSURE"):
            return {"score": 0.0, "is_rich": False, "clump_pct": 0.0, "structure_sharp": 0.0, "active_n": len(motile_tracks)}
        gray_s = cv2.cvtColor(cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        # Inspect central 84% of FOV so edge vignetting/vignette rings never masquerade as debris habitats
        inner = gray_s[7:83, 12:148]
        med = float(np.median(inner))
        if med >= 100.0:
            inner_f = inner.astype(np.float32)
            bg_bf = cv2.GaussianBlur(inner_f, (25, 25), 0)
            dev = np.abs(inner_f - bg_bf)
            mask = (dev >= 12.0).astype(np.uint8)
        else:
            dev = np.abs(inner.astype(np.float32) - med)
            mask = (dev >= 18.0).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total_px = float(inner.size)
        largest_area = 0
        largest_idx = -1
        for i in range(1, n_lbl):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a > largest_area:
                largest_area = a
                largest_idx = i
        clump_frac = largest_area / max(1.0, total_px)
        struct_sharp = 0.0
        if largest_idx > 0 and largest_area >= 12:
            gx = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(inner, cv2.CV_32F, 0, 1, ksize=3)
            gmag = cv2.magnitude(gx, gy)
            struct_sharp = float(np.mean(gmag[labels == largest_idx]))
        has_focused_floc = (0.008 <= clump_frac <= 0.36) and (struct_sharp >= 26.0)
        has_large_live = any(
            (2.0 * math.sqrt(max(1.0, t.area_px) / math.pi) * um_per_px) >= 36.0
            for t in motile_tracks
        )
        floc_pts = min(48.0, (clump_frac / 0.06) * 28.0 + min(20.0, (struct_sharp / 80.0) * 20.0)) if has_focused_floc else 0.0
        act_pts = min(55.0, len(motile_tracks) * 18.0 + len(sharp_tracks) * 14.0 + (22.0 if has_large_live else 0.0))
        score = round(min(100.0, floc_pts + act_pts), 1)
        is_rich = bool(has_focused_floc or len(motile_tracks) >= 2 or len(sharp_tracks) >= 2 or has_large_live)
        return {
            "score": score,
            "is_rich": is_rich,
            "clump_pct": round(clump_frac * 100.0, 2),
            "structure_sharp": round(struct_sharp, 1),
            "active_n": len(motile_tracks),
            "sharp_n": len(sharp_tracks),
        }

    def _update_dramatic_scene_change(
        self,
        bgr: np.ndarray,
        settled_frames: int,
        xy_moving: bool,
        z_moving: bool,
        suppressed: str,
        um_per_px: float,
    ) -> dict:
        """Detect dramatic large-organism arrivals or major localized scene changes while the stage is parked."""
        idle = {"active": False, "changed_pct": 0.0, "max_blob_pct": 0.0, "sharpness": 0.0, "bbox": None}
        z_recently_stepped = (time.monotonic() - max(float(getattr(self, "_last_z_moving_mono", 0.0)), float(getattr(self, "_camp_last_z_step_mono", 0.0)))) < 2.5
        if xy_moving or z_moving or z_recently_stepped or settled_frames < 5 or suppressed in ("FOCUS/ZOOM", "XY-JOG", "EXPOSURE", "MENISCUS", "DIFFUSER"):
            self._parked_bg_small = None
            self._parked_bg_frames = 0
            return idle

        h, w = bgr.shape[:2]
        tw, th = 160, 90
        cur_s = cv2.cvtColor(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._parked_bg_small is None or self._parked_bg_small.shape != cur_s.shape:
            self._parked_bg_small = cur_s.copy()
            self._parked_bg_frames = 1
            return idle

        # Reject global auto-exposure / lamp steps (>14 gray median shift) by re-anchoring cleanly
        if abs(float(np.median(cur_s)) - float(np.median(self._parked_bg_small))) > 14.0:
            self._parked_bg_small = cur_s.copy()
            self._parked_bg_frames = 1
            return idle

        self._parked_bg_frames += 1
        if self._parked_bg_frames < 10:
            cv2.accumulateWeighted(cur_s, self._parked_bg_small, 0.25)
            return idle

        diff = np.abs(cur_s - self._parked_bg_small)
        mask = (diff >= 20.0).astype(np.uint8)
        changed_frac = float(np.mean(mask))
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        max_area = 0
        best_i = -1
        for i in range(1, n_lbl):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a > max_area:
                max_area = a
                best_i = i
        max_blob_frac = max_area / float(tw * th)

        bbox_full = None
        blob_sharp = 0.0
        if best_i > 0 and max_area >= 12:
            sx = float(w) / float(tw)
            sy = float(h) / float(th)
            bx = max(0, int(round(stats[best_i, cv2.CC_STAT_LEFT] * sx)))
            by = max(0, int(round(stats[best_i, cv2.CC_STAT_TOP] * sy)))
            bw = max(16, min(w - bx, int(round(stats[best_i, cv2.CC_STAT_WIDTH] * sx))))
            bh = max(16, min(h - by, int(round(stats[best_i, cv2.CC_STAT_HEIGHT] * sy))))
            bbox_full = [bx, by, bw, bh]
            # Measure real optical sharpness of the arriving large organism!
            roi = cv2.cvtColor(bgr[by : by + bh, bx : bx + bw], cv2.COLOR_BGR2GRAY)
            if roi.size >= 64:
                if max(roi.shape) > 320:
                    sc_r = 320.0 / float(max(roi.shape))
                    roi = cv2.resize(roi, (max(16, int(roi.shape[1] * sc_r)), max(16, int(roi.shape[0] * sc_r))), interpolation=cv2.INTER_AREA)
                gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
                blob_sharp = float(np.percentile(gx * gx + gy * gy, 92))

        is_dramatic = bool(
            (0.016 <= max_blob_frac <= 0.55 and blob_sharp >= 300.0)
            or (0.030 <= changed_frac <= 0.55 and max_blob_frac >= 0.006 and blob_sharp >= 300.0)
        )
        # Adapt baseline slowly when dramatic organism is present so it remains detected across its full pass!
        alpha = 0.003 if is_dramatic else 0.035
        cv2.accumulateWeighted(cur_s, self._parked_bg_small, alpha)
        return {
            "active": is_dramatic,
            "changed_pct": round(changed_frac * 100.0, 2),
            "max_blob_pct": round(max_blob_frac * 100.0, 2),
            "sharpness": round(blob_sharp, 1),
            "bbox": bbox_full,
        }

    # ------------------------------------------------------------------
    # Overlay Hook & Agent Observation Bridge
    # ------------------------------------------------------------------
    @staticmethod
    def _enhance_frame_bgr(
        bgr: np.ndarray,
        clip_limit: float = 1.65,
        look_mode: str = "brightfield",
    ) -> np.ndarray:
        """Ultra-fast (<15 ms @ 720p/zoomed-1080p) brightfield & virtual optical-contrast pipeline.

        Modes:
          - raw:         untouched native camera frame
          - brightfield: reflect-padded flat-field (L=214) + pinhole dust eraser + AWB neutralization
                         + smooth water denoise + organism-protected unsharp + 1.32x true color
          - dic:         Pseudo-DIC 3D embossed directional gradient relief (warm gold lit / cool slate shadow)
          - rheinberg:   Virtual Rheinberg optical-gradient darkfield (velvety sapphire water + glowing
                         golden-amber organisms & bright refractive cilia halos, preserving green pigments)
        """
        mode = (look_mode or "brightfield").lower()
        if mode == "raw":
            return bgr

        if mode == "raw_wb":
            # Color-Corrected Natural Raw v2 (<1.2 ms @ 1080p via single 1D cv2.LUT):
            # 1. Pure per-channel neutral white-balance gain to remove pink/lavender LED sensor cast.
            # 2. On oblique/brightfield (mean_med >= 85), apply a smooth optical black/white levels
            #    tone curve (bg -> luminous pearl ~196, 1.42x micro-contrast, soft tanh toe & shoulder)
            #    so flat gray veiling haze lifts cleanly with ZERO CLAHE grain, ZERO edge halos,
            #    and ZERO highlight clipping — 100% pure 1080p optics!
            sample = bgr[::16, ::16].reshape(-1, 3).astype(np.float32)
            lum = sample.mean(axis=1)
            mid = sample[(lum >= 12.0) & (lum <= 238.0)]
            if len(mid) < 64:
                mid = sample
            ch_med = np.median(mid, axis=0)
            mean_med = float(np.mean(ch_med))
            if mean_med >= 12.0 and float(np.min(ch_med)) >= 6.0:
                gains = np.clip(mean_med / np.maximum(ch_med, 1.0), 0.78, 1.28)
                is_bf = mean_med >= 85.0
                lut = np.empty((256, 1, 3), dtype=np.uint8)
                idx = np.arange(256, dtype=np.float32)
                for ch_i in range(3):
                    v = idx * float(gains[ch_i])
                    if is_bf:
                        v = 196.0 + (v - mean_med) * 1.42
                        v = np.where(v > 226.0, 226.0 + 26.0 * np.tanh((v - 226.0) / 36.0), v)
                        v = np.where(v < 28.0, 28.0 - 26.0 * np.tanh((28.0 - v) / 36.0), v)
                    lut[:, 0, ch_i] = np.clip(np.round(v), 0, 255).astype(np.uint8)
                out_lut = cv2.LUT(bgr, lut)
                if is_bf:
                    # 3. Ultra-fast (<5 ms @ 1080p, 100% OpenCV AVX2 uint8) noise-gated optical PSF MTF clarity:
                    #    Zero background water grain boost (|delta| <= 5 -> 0), tanh-clamped <=28
                    #    so zero white ringing halos, restoring crisp chloroplast/cilia/cell-wall micro-detail!
                    mtf_u8 = getattr(AutonomyController, "_RAW_WB_MTF_U8_LUT", None)
                    if mtf_u8 is None:
                        d_u8 = np.arange(256, dtype=np.float32)
                        gate = np.clip((d_u8 - 5.0) / 5.0, 0.0, 1.0)
                        boost = np.tanh((d_u8 * 0.48 * gate) / 28.0) * 28.0
                        mtf_u8 = np.clip(np.round(boost), 0, 28).astype(np.uint8)
                        AutonomyController._RAW_WB_MTF_U8_LUT = mtf_u8
                    blur_mtf = cv2.GaussianBlur(out_lut, (5, 5), 1.4)
                    pos_b = cv2.LUT(cv2.subtract(out_lut, blur_mtf), mtf_u8)
                    neg_b = cv2.LUT(cv2.subtract(blur_mtf, out_lut), mtf_u8)
                    out_lut = cv2.subtract(cv2.add(out_lut, pos_b), neg_b)
                return out_lut
            return bgr

        if mode == "darkfield":
            # Halo-Free Filmic Darkfield Polish (~8-10 ms @ 720p — sustains 27-30 FPS live & recording!):
            # 1) Morphological OPEN + median + p55-capped background floor completely eliminates pitch-black
            #    "black moat" halos around bright organisms while still removing uneven condenser ring haze.
            # 2) Filmic Reinhard soft-shoulder LUT boosts dim translucent cilia/membranes while preventing
            #    255 neon-yellow highlight blowout so internal vacuoles & organelles remain visible!
            # 3) YCrCb chroma-only smoothing erases high-ISO magenta/green shadow snow while keeping
            #    full-resolution Y luma 100% razor-sharp!
            h_df, w_df = bgr.shape[:2]
            sw_df, sh_df = max(24, w_df // 16), max(16, h_df // 16)
            small_bgr = cv2.resize(bgr, (sw_df, sh_df), interpolation=cv2.INTER_AREA)
            has_mosaic_pad = (
                int(small_bgr[0, 0].max()) <= 3
                or int(small_bgr[-1, -1].max()) <= 3
                or int(small_bgr[0, -1].max()) <= 3
                or int(small_bgr[-1, 0].max()) <= 3
            )
            is_live_df = (max(w_df, h_df) < 2500) and (not has_mosaic_pad)
            # Clamp BOTH pitch-black air-bubble interiors AND bright glares to a narrow band around
            # clean-water background BEFORE smoothing the background floor — completely eliminating BOTH
            # gray cloudy halos around dark bubbles AND dark moats around bright organisms!
            sm_f = small_bgr.astype(np.float32)
            valid_mask_sm = np.max(small_bgr, axis=2) > 5
            if int(np.count_nonzero(valid_mask_sm)) >= 32:
                p50_bg = np.median(sm_f[valid_mask_sm], axis=0)
            else:
                p50_bg = np.median(sm_f.reshape(-1, 3), axis=0)
            if is_live_df:
                quad_cache = getattr(AutonomyController, "_DF_QUAD_X_CACHE", None)
                if quad_cache is None:
                    quad_cache = {}
                    AutonomyController._DF_QUAD_X_CACHE = quad_cache
                quad_x = quad_cache.get((sh_df, sw_df))
                if quad_x is None:
                    xn = np.linspace(-1.0, 1.0, sw_df, dtype=np.float32)
                    yn = np.linspace(-1.0, 1.0, sh_df, dtype=np.float32)
                    yy_q, xx_q = np.meshgrid(yn, xn, indexing="ij")
                    quad_x = np.stack(
                        [np.ones_like(xx_q), xx_q, yy_q, xx_q * xx_q, xx_q * yy_q, yy_q * yy_q],
                        axis=-1,
                    ).reshape(-1, 6)
                    quad_cache[(sh_df, sw_df)] = quad_x
                v_flat = valid_mask_sm.reshape(-1)
                y_flat = sm_f.reshape(-1, 3)
                if int(np.count_nonzero(v_flat)) >= 32:
                    eye6 = np.float32(1e-3) * np.eye(6, dtype=np.float32)
                    lum = y_flat[:, 1]
                    p50_l = float(np.median(lum[v_flat]))
                    m1 = v_flat & (lum >= max(6.0, p50_l - 22.0)) & (lum <= p50_l + 12.0)
                    if int(np.count_nonzero(m1)) < 24:
                        m1 = v_flat
                    xm1 = quad_x[m1]
                    coef1 = np.linalg.solve(xm1.T @ xm1 + eye6, xm1.T @ y_flat[m1])
                    pred1 = (quad_x @ coef1).reshape(sh_df, sw_df, 3)
                    res_abs = np.max(np.abs(sm_f - pred1), axis=2).reshape(-1)
                    m2 = v_flat & (res_abs <= 5.5)
                    if int(np.count_nonzero(m2)) >= 24:
                        xm2 = quad_x[m2]
                        coef2 = np.linalg.solve(xm2.T @ xm2 + eye6, xm2.T @ y_flat[m2])
                        surf = (quad_x @ coef2).reshape(sh_df, sw_df, 3)
                    else:
                        surf = pred1
                    lo_surf = np.maximum(0.0, p50_bg - 28.0)
                    hi_surf = np.minimum(255.0, p50_bg + 28.0)
                    surf = np.clip(surf, lo_surf[None, None, :], hi_surf[None, None, :])
                    p50_bg = np.median(surf[valid_mask_sm], axis=0)
                else:
                    surf = np.broadcast_to(p50_bg.reshape(1, 1, 3), (sh_df, sw_df, 3))
                sm_clean = np.clip(sm_f, np.maximum(0.0, surf - 2.0), np.minimum(255.0, surf + 4.0))
                bg_f = cv2.GaussianBlur(sm_clean, (11, 11), 0, borderType=cv2.BORDER_REFLECT_101)
            else:
                lo_clamp = np.maximum(0.0, p50_bg - 2.0)
                hi_clamp = np.minimum(255.0, p50_bg + 5.0)
                sm_clean = np.clip(sm_f, lo_clamp[None, None, :], hi_clamp[None, None, :])
                if has_mosaic_pad:
                    valid_sm = valid_mask_sm.astype(np.float32)
                    num_b = cv2.GaussianBlur(
                        sm_clean * valid_sm[:, :, None],
                        (15, 15),
                        0,
                        borderType=cv2.BORDER_REFLECT_101,
                    )
                    den_b = cv2.GaussianBlur(valid_sm, (15, 15), 0, borderType=cv2.BORDER_REFLECT_101)
                    bg_f = num_b / np.maximum(den_b[:, :, None], 0.08)
                else:
                    bg_f = cv2.GaussianBlur(sm_clean, (15 if max(w_df, h_df) >= 2500 else 11, 15 if max(w_df, h_df) >= 2500 else 11), 0, borderType=cv2.BORDER_REFLECT_101)

            if max(w_df, h_df) >= 2500:
                # Clip bright biological flocs above +14 while keeping dark-void clamp so tight (9x9)
                # rolling floor cancels 200px bubble glare halos & right-third smudges with ZERO dark-edge moat!
                g_cl = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
                v_cl = g_cl > 5
                if np.any(v_cl):
                    med_bgr_cl = np.median(small_bgr[v_cl], axis=0).astype(np.float32).reshape(1, 1, 3)
                    sm_hi_cl = np.minimum(sm_clean, med_bgr_cl + 14.0)
                else:
                    sm_hi_cl = sm_clean
                bg_f = cv2.GaussianBlur(sm_hi_cl, (9, 9), 0, borderType=cv2.BORDER_REFLECT_101)
                # Full-slide stitched mosaic polish:
                # 1) Partial AWB 1-pass 3-channel LUT cancels raw purple/magenta UVC cast (B~67, G~36, R~57)
                #    so maps match the lush emerald-green live darkfield instead of turning amber/orange!
                # 2) Exact 1.02x local rolling floor + air-cavity TIR suppression keeps open water velvety
                #    obsidian while gating negative chlorophyll absorption recovery strictly outside bubbles!
                g_sm = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
                v_g = g_sm[g_sm > 5]
                air_no_abs_sm = None
                if v_g.size >= 64:
                    med_g = float(np.median(v_g))
                    ring_b = ((g_sm < (med_g - 7.5)) | (g_sm > (med_g + 48.0))).astype(np.uint8) * 255
                    ring_cl = cv2.morphologyEx(ring_b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                    cnts, _ = cv2.findContours(ring_cl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    air_cav = np.zeros_like(ring_cl)
                    for cnt in cnts:
                        if cv2.contourArea(cnt) >= 30.0:
                            cv2.drawContours(air_cav, [cnt], -1, 255, thickness=cv2.FILLED)
                    dark_cav = ((g_sm > 4) & (g_sm < (med_g - 5.0))).astype(np.uint8) * 255
                    dark_cav = cv2.morphologyEx(dark_cav, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                    dark_cav = cv2.morphologyEx(dark_cav, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                    cnts_d, _ = cv2.findContours(dark_cav, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for cnt in cnts_d:
                        if cv2.contourArea(cnt) >= 55.0:
                            cv2.drawContours(air_cav, [cnt], -1, 255, thickness=cv2.FILLED)
                    air_inner = cv2.erode(air_cav, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    air_soft = cv2.GaussianBlur(air_inner.astype(np.float32) / 255.0, (7, 7), 0)
                    bg_small_f = bg_f * 1.02 + air_soft[:, :, None] * 26.0
                    # Dilated bubble exclusion mask so dark bubble voids & meniscus rims stay obsidian
                    air_no_abs_sm = cv2.dilate(air_cav, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
                else:
                    bg_small_f = bg_f * 1.02

                # 1-pass Partial AWB matching live Full-360 Darkfield (restores natural emerald chlorophyll green!)
                bg_mean = float(np.mean(p50_bg))
                if bg_mean >= 14.0 and float(np.min(p50_bg)) >= 8.0:
                    gains = np.clip((bg_mean / np.maximum(p50_bg, 8.0)) ** 0.72, 0.72, 1.45)
                else:
                    gains = np.ones(3, dtype=np.float32)
                x256 = np.arange(256, dtype=np.float32)
                lut_awb = np.clip(x256[:, None] * gains[None, :], 0.0, 255.0).astype(np.uint8).reshape(1, 256, 3)
                bal = cv2.LUT(bgr, lut_awb)
                bg_small = np.clip(bg_small_f * gains[None, None, :], 0.0, 255.0).astype(np.uint8)
                bg_floor = cv2.resize(bg_small, (w_df, h_df), interpolation=cv2.INTER_LINEAR)

                # Positive oblique scatter (luminous filmic organelles, <=234/255)
                x_pos = np.maximum(0.0, x256 - 1.5) / 253.5
                lut_pos = np.clip(234.0 * ((2.65 * x_pos) / (1.0 + 1.80 * x_pos)), 0.0, 236.0).astype(np.uint8)
                toned = cv2.LUT(cv2.subtract(bal, bg_floor), lut_pos)

                # Negative oblique absorption recovery (restores dark chlorophyll-green algae/microbes!)
                # Memory-lean per-channel blend (safe on 97+ MP stitched mosaics) & masked outside bubbles.
                x_abs = np.maximum(0.0, x256 - 4.5) / 80.0
                lut_abs = np.clip(185.0 * ((2.25 * x_abs) / (1.0 + 1.40 * x_abs)), 0.0, 185.0).astype(np.uint8)
                abs_gray = cv2.cvtColor(cv2.subtract(bg_floor, bal), cv2.COLOR_BGR2GRAY)
                if air_no_abs_sm is not None:
                    air_excl_full = cv2.resize(
                        air_no_abs_sm.astype(np.uint8) * 255,
                        (w_df, h_df),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    abs_gray[air_excl_full > 0] = 0
                if has_mosaic_pad:
                    abs_gray[np.max(bgr, axis=2) <= 3] = 0
                abs_gain = cv2.LUT(abs_gray, lut_abs)
                # Suppress UVC shadow magenta noise inside opaque detritus cores (prevents flat purple blotches!)
                bal_g_m = bal[:, :, 1]
                mag_excess_m = np.maximum(bal[:, :, 0], bal[:, :, 2]).astype(np.int16) - bal_g_m.astype(np.int16)
                abs_gain[(bal_g_m <= 10) & (mag_excess_m >= 10)] >>= 2
                for ch_i in range(3):
                    ch_abs = cv2.multiply(bal[:, :, ch_i], abs_gain, scale=1.0 / 56.0)
                    toned[:, :, ch_i] = cv2.add(toned[:, :, ch_i], ch_abs)
                if has_mosaic_pad:
                    toned[np.max(bgr, axis=2) <= 3] = 0
            else:
                # Full-360 Absorption-Recovered Filmic Darkfield (100% uint8 AVX2 SIMD, ~17ms @ 720p / ~38ms @ 1080p):
                # 1) Partial AWB 1-pass 3-channel LUT cancels raw purple/magenta UVC cast while boosting natural green!
                bg_mean = float(np.mean(p50_bg))
                if bg_mean >= 14.0 and float(np.min(p50_bg)) >= 8.0:
                    gains = np.clip((bg_mean / np.maximum(p50_bg, 8.0)) ** 0.72, 0.72, 1.45)
                else:
                    gains = np.ones(3, dtype=np.float32)
                x256 = np.arange(256, dtype=np.float32)
                lut_awb = np.clip(x256[:, None] * gains[None, :], 0.0, 255.0).astype(np.uint8).reshape(1, 256, 3)
                bal = cv2.LUT(bgr, lut_awb)
                bg_bal = cv2.resize(
                    np.clip(bg_f * gains[None, None, :], 0.0, 255.0).astype(np.uint8),
                    (w_df, h_df),
                    interpolation=cv2.INTER_LINEAR,
                )
                # 2) Positive oblique scatter -> luminous filmic organelles (<=238/255, zero blowout!)
                if is_live_df:
                    lut_pos = getattr(AutonomyController, "_DF_LIVE_LUT_POS", None)
                    lut_abs = getattr(AutonomyController, "_DF_LIVE_LUT_ABS", None)
                    if lut_pos is None or lut_abs is None:
                        xp = np.maximum(0.0, x256 - 3.2) / 251.8
                        xpow = np.power(xp, 0.80)
                        base_pos = 238.0 * ((2.95 * xpow) / (1.0 + 2.05 * xpow))
                        toe_t = np.clip((x256 - 2.8) / 4.5, 0.0, 1.0)
                        toe_w = toe_t * toe_t * (3.0 - 2.0 * toe_t)
                        lut_pos = np.clip(base_pos * toe_w, 0.0, 238.0).astype(np.uint8)

                        xa = np.maximum(0.0, x256 - 5.5) / 100.0
                        lut_abs = np.clip(175.0 * ((2.25 * xa) / (1.0 + 1.45 * xa)), 0.0, 175.0).astype(np.uint8)
                        AutonomyController._DF_LIVE_LUT_POS = lut_pos
                        AutonomyController._DF_LIVE_LUT_ABS = lut_abs
                else:
                    x_pos = np.maximum(0.0, x256 - 1.0) / 254.0
                    lut_pos = np.clip(232.0 * ((2.65 * x_pos) / (1.0 + 1.85 * x_pos)), 0.0, 236.0).astype(np.uint8)
                    x_abs = np.maximum(0.0, x256 - 5.5) / 115.0
                    lut_abs = np.clip(175.0 * ((2.20 * x_abs) / (1.0 + 1.45 * x_abs)), 0.0, 175.0).astype(np.uint8)
                pos_toned = cv2.LUT(cv2.subtract(bal, bg_bal), lut_pos)
                # 3) Negative oblique absorption (crushed lower 70% of green/dense microbes!) -> recovered
                # into translucent cellular luminance tinted by balanced transmitted cellular color!
                abs_gray = cv2.cvtColor(cv2.subtract(bg_bal, bal), cv2.COLOR_BGR2GRAY)
                abs_gain = cv2.LUT(abs_gray, lut_abs)
                # Suppress UVC shadow magenta noise inside opaque detritus cores (prevents flat purple blotches!)
                bal_g_l = bal[:, :, 1]
                mag_excess_l = np.maximum(bal[:, :, 0], bal[:, :, 2]).astype(np.int16) - bal_g_l.astype(np.int16)
                if is_live_df:
                    abs_gain[(bal_g_l <= 14) & (mag_excess_l >= 8)] >>= 2
                else:
                    abs_gain[(bal_g_l <= 10) & (mag_excess_l >= 10)] >>= 2
                abs_toned = cv2.multiply(bal, cv2.cvtColor(abs_gain, cv2.COLOR_GRAY2BGR), scale=1.0 / 56.0)
                toned = cv2.add(pos_toned, abs_toned)
                if has_mosaic_pad:
                    toned[np.max(bgr, axis=2) <= 3] = 0
                # 4) Ultra-fast isolated red CMOS hot-pixel killer (zero blur to real organisms!)
                r_c = toned[:, :, 2]
                r_med = cv2.medianBlur(r_c, 3)
                hot = (cv2.subtract(r_c, r_med) > 26) & (cv2.subtract(r_c, toned[:, :, 1]) > 24)
                if np.any(hot):
                    toned[:, :, 2] = np.where(hot, r_med, r_c)
                if is_live_df:
                    return cv2.addWeighted(toned, 1.15, cv2.GaussianBlur(toned, (3, 3), 0.85), -0.15, 0)
                return cv2.addWeighted(toned, 1.16, cv2.GaussianBlur(toned, (3, 3), 0.85), -0.16, 0)
            # YCrCb: crisp luma detail + tight 3x3 chroma denoise + highlight-rim chromatic fringe rolloff
            ycrcb = cv2.cvtColor(toned, cv2.COLOR_BGR2YCrCb)
            y_ch = ycrcb[:, :, 0]
            y_blur = cv2.GaussianBlur(y_ch, (3, 3), 0.85)
            y_sharp = cv2.addWeighted(y_ch, 1.22, y_blur, -0.22, 0)
            cr = cv2.GaussianBlur(ycrcb[:, :, 1], (3, 3), 0).astype(np.float32)
            cb = cv2.GaussianBlur(ycrcb[:, :, 2], (3, 3), 0).astype(np.float32)
            hi_w = np.clip((y_sharp.astype(np.float32) - 188.0) / 52.0, 0.0, 0.72)
            cr = 128.0 + (cr - 128.0) * (1.0 - hi_w)
            cb = 128.0 + (cb - 128.0) * (1.0 - hi_w)
            ycrcb[:, :, 0] = y_sharp
            ycrcb[:, :, 1] = np.clip(cr, 0, 255).astype(np.uint8)
            ycrcb[:, :, 2] = np.clip(cb, 0, 255).astype(np.uint8)
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        h, w = l_ch.shape[:2]
        sw, sh = max(24, w // 8), max(16, h // 8)
        small_l = cv2.resize(l_ch, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        illum_small = cv2.GaussianBlur(small_l, (21, 21), 0, borderType=cv2.BORDER_REFLECT_101)
        illum = cv2.resize(illum_small, (w, h), interpolation=cv2.INTER_LINEAR)

        target_l = 188.0 if mode == "dic" else 214.0
        l_flat = np.clip(l_ch.astype(np.float32) * (target_l / np.maximum(illum, 32.0)), 0.0, 255.0).astype(np.uint8)

        # Fast isolated 1-4 px dead-pixel / pinhole sensor-dust eraser (~2 ms, leaves real organisms untouched!)
        med5 = cv2.medianBlur(l_flat, 5)
        pinhole = (l_flat.astype(np.int16) < (med5.astype(np.int16) - 18)) & (med5 > int(target_l - 28))
        if np.any(pinhole):
            l_flat = np.where(pinhole, med5, l_flat)

        # Auto-neutralize brightfield camera AWB color cast (e.g. magenta drift)
        med_a = float(np.median(a_ch[::8, ::8]))
        med_b = float(np.median(b_ch[::8, ::8]))
        a_shift = (med_a - 128.0) * 0.90
        b_shift = (med_b - 128.0) * 0.90
        a_neut = a_ch.astype(np.float32) - a_shift
        b_neut = b_ch.astype(np.float32) - b_shift

        l_f = l_flat.astype(np.float32)

        if mode == "rheinberg":
            # Virtual Rheinberg Darkfield Color: velvety sapphire water + luminous golden-amber/emerald microbes!
            l_den = cv2.GaussianBlur(l_f, (3, 3), 0)
            gx = cv2.Sobel(l_den, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(l_den, cv2.CV_32F, 0, 1, ksize=3)
            edge_mag = cv2.magnitude(gx, gy)
            # Clean knee eliminates open-water noise speckles so sapphire background stays velvety smooth!
            opacity = np.maximum(0.0, (target_l - l_den) - 7.5) * 2.55
            scatter = np.maximum(0.0, edge_mag - 12.5) * 1.45
            sig_u8 = np.clip(np.maximum(opacity, scatter), 0.0, 255.0).astype(np.uint8)
            # Fast 256-entry LUT gamma (~0.2 ms vs 30 ms np.power!)
            lut_g = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.78) * 255.0, 0.0, 255.0).astype(np.uint8)
            glow = cv2.LUT(sig_u8, lut_g).astype(np.float32) * (1.0 / 255.0)
            halo = np.clip(scatter * (1.0 / 255.0), 0.0, 1.0)

            b_out = np.clip(52.0 * (1.0 - glow * 0.72) + glow * 88.0 + halo * 52.0, 0.0, 255.0)
            g_out = np.clip(22.0 * (1.0 - glow * 0.55) + glow * 204.0 + halo * 40.0, 0.0, 255.0)
            r_out = np.clip(9.0 * (1.0 - glow * 0.40) + glow * 248.0 + np.maximum(0.0, b_neut - 128.0) * glow * 0.55, 0.0, 255.0)
            # Preserve real green chlorophyll tint inside algae/chloroplasts
            green_pig = np.clip((128.0 - a_neut - 4.0) / 24.0, 0.0, 1.0) * glow
            g_out = np.clip(g_out + green_pig * 45.0, 0.0, 255.0)
            r_out = np.clip(r_out - green_pig * 65.0, 0.0, 255.0)
            return cv2.merge((b_out.astype(np.uint8), g_out.astype(np.uint8), r_out.astype(np.uint8)))

        # Fast half-res background smoother (~0.6 ms — visually identical to bilateral on flat open water!)
        l_bg_smooth = cv2.resize(
            cv2.GaussianBlur(cv2.resize(l_flat, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (5, 5), 0),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)

        if mode == "dic":
            # Pseudo-DIC 3D Optical Relief: directional 45-deg gradient creates Zeiss Nomarski sculpted look!
            l_den = cv2.GaussianBlur(l_f, (3, 3), 0)
            gx = cv2.Sobel(l_den, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(l_den, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = cv2.magnitude(gx, gy)
            rel_weight = np.clip((grad_mag - 6.0) / 14.0, 0.0, 1.0)
            relief = np.clip((gx + gy) * 0.65, -72.0, 72.0) * rel_weight
            fg_w = np.clip((target_l - l_f - 5.0) / 12.0, 0.0, 1.0)
            l_base = l_bg_smooth * (1.0 - fg_w) + l_f * fg_w
            deficit = np.maximum(0.0, target_l - l_base)
            l_out = np.clip(l_base - deficit * 0.35 + relief, 0.0, 255.0).astype(np.uint8)
            a_dic = np.clip(128.0 + (a_neut - 128.0) * 1.18 + relief * 0.08, 0.0, 255.0).astype(np.uint8)
            b_dic = np.clip(128.0 + (b_neut - 128.0) * 1.18 + relief * 0.28 - 4.0, 0.0, 255.0).astype(np.uint8)
            return cv2.cvtColor(cv2.merge((l_out, a_dic, b_dic)), cv2.COLOR_LAB2BGR)

        # Default: Clean Luminous Brightfield with organism-protected unsharp + richer natural color
        l_blur3 = cv2.GaussianBlur(l_f, (3, 3), 0)
        detail = np.clip(l_f - l_blur3, -18.0, 18.0)
        l_sharp = np.clip(l_f + 0.30 * detail, 0.0, 255.0)
        fg_w = np.clip((target_l - l_f - 6.0) / 10.0, 0.0, 1.0)
        l_clean = l_bg_smooth * (1.0 - fg_w) + l_sharp * fg_w

        deficit = np.maximum(0.0, target_l - l_clean)
        excess = np.maximum(0.0, l_clean - target_l)
        gain = 1.78 if clip_limit >= 1.5 else 1.55
        boosted_def = np.where(deficit > 5.0, 5.0 + (deficit - 5.0) * gain, deficit * 0.75)
        l_out = np.clip(target_l - boosted_def + excess * 0.50, 0.0, 255.0).astype(np.uint8)

        a_out = np.clip(128.0 + (a_neut - 128.0) * 1.32, 0.0, 255.0).astype(np.uint8)
        b_out = np.clip(128.0 + (b_neut - 128.0) * 1.32, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(cv2.merge((l_out, a_out, b_out)), cv2.COLOR_LAB2BGR)

    def _step_digital_zoom_rect(
        self,
        w: int,
        h: int,
        zoom_setting: str,
        tracks: list[TrackedMicrobe],
        locked_id: Optional[int],
        user_roi: Optional[dict],
        recording: bool,
    ) -> tuple[float, int, int, int, int]:
        """Update smooth digital follow-zoom gimbal and return (zoom, x0, y0, cw, ch)."""
        if zoom_setting == "auto":
            has_subject = (locked_id is not None) or recording or (user_roi is not None)
            camp_z = 1.25 if bool(self._mission.get("camp_xy", False)) else 1.50
            # Single steady cinema zoom (1.25x in Habitat Watch, 1.50x in Chase, 1.0x when patrolling) — NEVER pump!
            target_z = float(self._clip_locked_zoom if (recording and self._clip_locked_zoom > 1.02) else (camp_z if has_subject else 1.0))
        else:
            try:
                target_z = float(np.clip(float(zoom_setting), 1.0, 3.0))
            except Exception:
                target_z = 1.0

        # Keep live digital crop centered during active stage tracking/recording so digital pan NEVER
        # fights the physical XY stage (eliminates phase-lagged double-jerk!). Only gently pan for user ROI.
        tx_norm, ty_norm = 0.5, 0.5
        if (not recording) and user_roi is not None and "bbox" in user_roi:
            ux, uy, uw, uh = user_roi["bbox"]
            tx_norm = float(np.clip((ux + uw * 0.5) / max(1.0, float(w)), 0.15, 0.85))
            ty_norm = float(np.clip((uy + uh * 0.5) / max(1.0, float(h)), 0.15, 0.85))

        with self._lock:
            if recording:
                # Freeze zoom rock-solid throughout the entire recording (zero breathing / zero pumping!)
                self._zoom_curr = target_z
                self._zoom_cx = 0.5
                self._zoom_cy = 0.5
            else:
                self._zoom_curr = self._zoom_curr + 0.08 * (target_z - self._zoom_curr)
                if abs(self._zoom_curr - target_z) < 0.01:
                    self._zoom_curr = target_z
                self._zoom_cx += 0.10 * (tx_norm - self._zoom_cx)
                self._zoom_cy += 0.10 * (ty_norm - self._zoom_cy)
            z = float(self._zoom_curr)
            cx_n, cy_n = float(self._zoom_cx), float(self._zoom_cy)

        if z <= 1.02:
            return 1.0, 0, 0, w, h
        cw = max(160, int(round(w / z)) & ~1)
        ch = max(90, int(round(h / z)) & ~1)
        x0 = int(round(cx_n * w - cw * 0.5))
        y0 = int(round(cy_n * h - ch * 0.5))
        x0 = max(0, min(w - cw, x0))
        y0 = max(0, min(h - ch, y0))
        return z, x0, y0, cw, ch

    def _enhance_clip_still_bgr(self, bgr: np.ndarray, fixed_look: Optional[str] = None) -> np.ndarray:
        """Apply ONLY the active Optical Look (without digital-zoom cropping) for full-res best_frame & best_crop.

        LOCK-FREE by design (never acquires `self._lock`) so background recorder threads can NEVER deadlock
        against `_vision_loop` calling `recorder.stop()` while holding `self._lock`!
        """
        look_mode = fixed_look if fixed_look is not None else (self._look_mode if self._contrast_enhance else "raw")
        if look_mode != "raw":
            return self._enhance_frame_bgr(bgr, clip_limit=1.75, look_mode=look_mode)
        return bgr

    def _render_clip_frame_bgr(
        self,
        bgr: np.ndarray,
        fixed_zoom: Optional[float] = None,
        fixed_look: Optional[str] = None,
        fixed_cx: Optional[float] = None,
        fixed_cy: Optional[float] = None,
    ) -> np.ndarray:
        """Crop fixed subject-centered Digital Zoom out of native 1080p FIRST, resize to 1280x720, then apply Optical Look.

        LOCK-FREE by design (never acquires `self._lock`) — eliminates AB-BA deadlock and guarantees
        0.0 px digital pan drift across pre-roll and all live frames while centering the organism!
        """
        look_mode = fixed_look if fixed_look is not None else (self._look_mode if self._contrast_enhance else "raw")
        z_src = float(fixed_zoom) if fixed_zoom is not None else float(self._clip_locked_zoom)
        z = z_src if z_src > 1.02 else 1.0
        cx_n = float(fixed_cx) if fixed_cx is not None else float(getattr(self, "_clip_locked_cx", 0.5))
        cy_n = float(fixed_cy) if fixed_cy is not None else float(getattr(self, "_clip_locked_cy", 0.5))
        h, w = bgr.shape[:2]
        src = bgr
        if z > 1.02:
            cw = max(160, int(round(w / z)) & ~1)
            ch = max(90, int(round(h / z)) & ~1)
            x0 = max(0, min(w - cw, int(round(cx_n * w - cw * 0.5))))
            y0 = max(0, min(h - ch, int(round(cy_n * h - ch * 0.5))))
            src = bgr[y0 : y0 + ch, x0 : x0 + cw]
        if src.shape[1] != 1280 and w >= 1280:
            tw = 1280
            th = max(90, int(round(src.shape[0] * 1280.0 / float(src.shape[1]))) & ~1)
            interp = cv2.INTER_AREA if src.shape[1] > 1280 else cv2.INTER_LANCZOS4
            src = cv2.resize(src, (tw, th), interpolation=interp)
        if look_mode != "raw":
            src = self._enhance_frame_bgr(src, clip_limit=1.75, look_mode=look_mode)
        return src

    def _render_overlay_hook(self, bgr: np.ndarray) -> np.ndarray:
        with self._lock:
            overlay_on = self._overlay_enabled
            enhance_on = self._contrast_enhance
            look_mode = self._look_mode if enhance_on else "raw"
            zoom_setting = self._zoom_setting
            mode = self._mode
            hold_on = self._hold_focus_enabled
            hold_state = self._hold_focus_state
            hold_sharp = self._hold_focus_sharpness
            tilt_x, tilt_y = self._tilt_slope
            tracks = list(self._tracks)
            locked_id = self._locked_id
            state_label = self._auto_state
            z_trend = self.z_chaser.trend_symbol
            recording = self.recorder.is_recording
            suppressed = self._frame_metrics.get("suppressed")
            ai_active = self._ai_control_active
            ai_task = self._ai_control_task
            focus_busy = self._focus_busy
            user_roi = self._public_user_roi()

        orig_h, orig_w = bgr.shape[:2]
        z_eff, zx0, zy0, zcw, zch = self._step_digital_zoom_rect(
            orig_w, orig_h, zoom_setting, tracks, locked_id, user_roi, recording
        )
        with self._lock:
            self._last_view_rect = (int(zx0), int(zy0), int(zcw), int(zch))

        # Crop FIRST out of native 1080p sensor, then downscale wide 1.0x preview to crisp 1280x720
        # BEFORE running Optical Look shaders so live MJPEG sustains silky 22-29 fps while 1.5x-2.5x
        # Digital Follow-Zoom uses 100% native 1920x1080 sensor pixels (1:1 lossless at 1.5x)!
        out_w = min(orig_w, 1280)
        out_h = max(90, int(round(out_w * orig_h / float(orig_w))) & ~1)
        if z_eff > 1.02:
            roi = bgr[zy0 : zy0 + zch, zx0 : zx0 + zcw]
            styled = self._enhance_frame_bgr(roi, clip_limit=1.75, look_mode=look_mode) if look_mode != "raw" else roi
            interp = cv2.INTER_AREA if zcw >= out_w else cv2.INTER_LANCZOS4
            out = cv2.resize(styled, (out_w, out_h), interpolation=interp) if (zcw != out_w or zch != out_h) else styled
        else:
            disp_src = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR) if orig_w > out_w else bgr
            out = self._enhance_frame_bgr(disp_src, clip_limit=1.75, look_mode=look_mode) if look_mode != "raw" else disp_src

        # Dedicated immutable copy for Clean Public View & Public CV Boxes (NEVER mutated by admin banners!)
        clean_styled_bgr = out.copy()
        public_cv_bgr = clean_styled_bgr
        out = clean_styled_bgr.copy()

        sx = out_w / float(max(1, zcw))
        sy = out_h / float(max(1, zch))

        if mode != "off":
            cal = self.stage.get_calibration()
            base_um_per_px = float(cal["objectives"][cal["active_objective"]].get("um_per_px", 0.65)) / max(0.25, orig_w / 1280.0)
            # Effective um/px on the displayed output image (scales accurately with digital zoom!)
            disp_um_per_px = base_um_per_px / sx

            # Project track coordinates cleanly into the zoomed display viewport without mutating originals
            vis_tracks: list[TrackedMicrobe] = []
            if z_eff > 1.02 or abs(sx - 1.0) > 1e-3:
                for tr in tracks:
                    tx, ty, tw, th = tr.bbox
                    nx = int(round((tx - zx0) * sx))
                    ny = int(round((ty - zy0) * sy))
                    nw = max(8, int(round(tw * sx)))
                    nh = max(8, int(round(th * sy)))
                    if (nx + nw) < 0 or (ny + nh) < 0 or nx >= out_w or ny >= out_h:
                        continue
                    proxy = SimpleNamespace(
                        track_id=tr.track_id,
                        bbox=(nx, ny, nw, nh),
                        cx=(tr.cx - zx0) * sx,
                        cy=(tr.cy - zy0) * sy,
                        vx_px_s=tr.vx_px_s * sx,
                        vy_px_s=tr.vy_px_s * sy,
                        speed_px_s=tr.speed_px_s * sx,
                        area_px=tr.area_px * sx * sy,
                        focus_score=tr.focus_score,
                        peak_focus_score=tr.peak_focus_score,
                        motion_cue=tr.motion_cue,
                        age_frames=tr.age_frames,
                        hits=tr.hits,
                        misses=tr.misses,
                        total_travel_px=tr.total_travel_px * sx,
                        interest_score=tr.interest_score,
                        taxon_label=tr.taxon_label,
                        taxon_confidence=tr.taxon_confidence,
                        taxon_group=tr.taxon_group,
                        confidence=tr.confidence,
                        trail=deque((((px - zx0) * sx, (py - zy0) * sy) for px, py in tr.trail), maxlen=22),
                    )
                    vis_tracks.append(proxy)
            else:
                vis_tracks = tracks

            # Clean public showcase CV frame (pale-mint boxes + trails + scale bar, ZERO orange/debug bars!)
            # Always generated independently of the admin HUD toggle so /live & :8001 viewers control CV Boxes themselves!
            public_cv_bgr = draw_tracking_overlay(
                clean_styled_bgr,
                vis_tracks,
                locked_id,
                mode,
                state_label,
                z_trend,
                recording,
                disp_um_per_px,
                suppressed=None,
                species_summary=None,
                public_showcase=True,
            )

            if overlay_on:
                out = draw_tracking_overlay(
                    clean_styled_bgr,
                    vis_tracks,
                    locked_id,
                    mode,
                    state_label,
                    z_trend,
                    recording,
                    disp_um_per_px,
                    suppressed=suppressed,
                    species_summary=self.diversity.summary_items(limit=3),
                    public_showcase=False,
                )

        if hasattr(self.camera, "set_public_display_frames"):
            self.camera.set_public_display_frames(public_cv_bgr, clean_styled_bgr)

        # Compact Optical Look & Digital Zoom badge (top-left under main banner when zoomed or stylized)
        if overlay_on and (z_eff > 1.04 or look_mode in ("dic", "rheinberg", "raw_wb")):
            if out is bgr:
                out = bgr.copy()
            parts = []
            if look_mode == "dic":
                parts.append("DIC 3D")
            elif look_mode == "rheinberg":
                parts.append("RHEINBERG")
            elif look_mode == "raw_wb":
                parts.append("RAW WB")
            if z_eff > 1.04:
                parts.append(f"ZOOM {z_eff:.1f}x")
            opt_lbl = " | ".join(parts)
            (ow, oh), _ = cv2.getTextSize(opt_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(out, (8, 36), (20 + ow, 56), (20, 24, 30), -1)
            cv2.rectangle(out, (8, 36), (20 + ow, 56), (217, 90, 17), 1)
            cv2.putText(out, opt_lbl, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 200, 140), 1, cv2.LINE_AA)

        if overlay_on and user_roi is not None:
            if out is bgr:
                out = bgr.copy()
            ux, uy, uw, uh = [int(v) for v in user_roi["bbox"]]
            ux = int(round((ux - zx0) * sx))
            uy = int(round((uy - zy0) * sy))
            uw = max(8, int(round(uw * sx)))
            uh = max(8, int(round(uh * sy)))
            cv2.rectangle(out, (ux, uy), (ux + uw, uy + uh), (29, 108, 242), 2)
            u_lbl = f"USER: {user_roi['label']}" if user_roi.get("label") else "USER REF"
            u_lbl += f" | F:{user_roi.get('sharpness', 0):.0f}"
            cv2.putText(out, u_lbl, (max(4, ux), max(18, uy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 185, 255), 1, cv2.LINE_AA)

        auto_banner_active = ai_active or focus_busy or mode in ("autonomous", "track_live")
        if auto_banner_active:
            if out is bgr:
                out = bgr.copy()
            h, w = out.shape[:2]
            if ai_active:
                ai_label = f"AI IN CONTROL: {ai_task}" if ai_task else "AI IN CONTROL"
            elif focus_busy:
                ai_label = "AI IN CONTROL: AUTO FOCUS"
            elif mode == "autonomous":
                ai_label = f"AI IN CONTROL: AUTONOMOUS ({state_label})"
            else:
                ai_label = "AI IN CONTROL: LIVE TRACK"
            (tw, th), _ = cv2.getTextSize(ai_label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            x0 = max(8, (w - tw) // 2 - 10)
            cv2.rectangle(out, (x0, 8), (x0 + tw + 20, 18 + th + 6), (18, 28, 48), -1)
            cv2.rectangle(out, (x0, 8), (x0 + tw + 20, 18 + th + 6), (29, 108, 242), 2)
            cv2.putText(out, ai_label, (x0 + 10, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 185, 255), 1, cv2.LINE_AA)

        if overlay_on and hold_on:
            if out is bgr:
                out = bgr.copy()
            h, w = out.shape[:2]
            tilt_txt = f" | TILT {tilt_x:+.1f}" if (abs(tilt_x) > 0.05 or abs(tilt_y) > 0.05) else ""
            label = f"HOLD FOCUS: {hold_state} | S={hold_sharp:.0f}{tilt_txt}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            x0 = max(8, w - tw - 22)
            cv2.rectangle(out, (x0, 8), (w - 8, 18 + th + 6), (18, 22, 26), -1)
            color = (70, 220, 120) if hold_state == "LOCKED" else (50, 180, 255)
            cv2.rectangle(out, (x0, 8), (w - 8, 18 + th + 6), color, 1)
            cv2.putText(out, label, (x0 + 8, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
        return out

    def get_agent_observation(self, include_base64_frame: bool = False) -> dict:
        """Structured snapshot designed for an AI agent / VLM hooked into the live microscope."""
        status = self.get_status()
        stage_pos = self.stage.get_positions_snapshot()
        recent = self.catalog.list_encounters(limit=10)

        payload: dict = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "vision": status,
            "stage_positions_deg": stage_pos,
            "camera": self.camera.get_status(),
            "pump": {
                "connected": self.relay.get_status().get("connected"),
                "running": self.relay.get_status().get("running"),
            },
            "recent_encounters": recent,
        }
        if include_base64_frame:
            jpg = self.camera.get_latest_jpeg(overlay=True)
            payload["live_frame_jpeg_b64"] = base64.b64encode(jpg).decode("ascii") if jpg else None
        return payload

    def get_status(self) -> dict:
        cal = self.stage.get_calibration()
        obj_name = cal["active_objective"]

        with self._lock:
            res_scale = max(0.25, float(self._last_frame_w) / 1280.0)
            um_per_px = float(cal["objectives"][obj_name].get("um_per_px", 0.65)) / res_scale
            tracks_out = [t.to_dict(um_per_px=um_per_px) for t in self._tracks[:12]]
            locked_track = next((t for t in tracks_out if t["track_id"] == self._locked_id), None)
            return {
                "mode": self._mode,
                "auto_state": self._auto_state,
                "active_objective": obj_name,
                "auto_record": self._auto_record,
                "z_chase_enabled": self._z_chase_enabled,
                "overlay_enabled": self._overlay_enabled,
                "contrast_enhance": self._contrast_enhance,
                "look_mode": self._look_mode,
                "digital_zoom": self._zoom_setting,
                "effective_zoom": round(self._zoom_curr, 2),
                "recording": self.recorder.is_recording,
                "active_encounter_id": self.recorder.active_encounter_id,
                "locked_track_id": self._locked_id,
                "locked_track": locked_track,
                "track_count": len(tracks_out),
                "tracks": tracks_out,
                "worker_alive": bool(self._worker is not None and self._worker.is_alive()),
                "vision_fps": (
                    round(self._vision_fps, 1)
                    if (self._last_vision_tick_mono > 0.0 and (time.monotonic() - self._last_vision_tick_mono) < 2.5)
                    else 0.0
                ),
                "z_trend": self.z_chaser.trend_symbol,
                "focus": {
                    "busy": self._focus_busy,
                    "hold_enabled": self._hold_focus_enabled,
                    "state": self._hold_focus_state,
                    "sharpness": round(self._hold_focus_sharpness, 1),
                    "signed_z_pred": self._signed_z_pred,
                    "signed_z_calibrated": self._defocus_cue_slope != 0,
                    "focus_band_deg": cal["objectives"][obj_name].get("focus_band_deg"),
                    "tilt_dz_dx": self._tilt_slope[0],
                    "tilt_dz_dy": self._tilt_slope[1],
                    "tilt_points": len(self._tilt_samples),
                    "active_plane": (self._focus_peak_idx + 1) if self._focus_peak_idx >= 0 else 0,
                    "total_planes": len(self._focus_peaks),
                    "last_elapsed_s": self._last_focus_time_s,
                    "peaks": list(self._focus_peaks),
                    "z_profile": list(self._z_profile),
                },
                "mission": dict(self._mission),
                "mission_presets": {k: {"label": v["label"], **{pk: pv for pk, pv in v.items() if pk != "label"}} for k, v in MISSION_PRESETS.items()},
                "aoi": dict(self._aoi_info),
                "dramatic_event": dict(self._dramatic_event),
                "last_servo_cmd_deg": dict(self._last_cmd_deg),
                "frame_metrics": dict(self._frame_metrics),
                "last_record_block": dict(self._last_record_block),
                "agent_directive": dict(self._agent_directive),
                "ai_control": {
                    "active": self._ai_control_active,
                    "task": self._ai_control_task,
                },
                "user_roi": self._public_user_roi(),
                "species_summary": [
                    {"label": lbl, "seen": s, "recorded": r}
                    for lbl, s, r in self.diversity.summary_items(limit=6)
                ],
                "post_pump_search": self._post_pump_search_active,
                "longrun": {
                    "enabled": bool(self._longrun.get("enabled")),
                    "thermal_paused": bool(self._thermal_pause_active),
                    "low_disk_guard": bool(self._low_disk_guard_active),
                    "bus_degraded": bool(self._bus_offline_paused),
                },
                "events": [e.to_dict() for e in self._events],
            }
