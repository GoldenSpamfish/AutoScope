"""Encounter clip recorder (browser-native WebM + JSONL telemetry + sharpest vignettes) & SQLite catalog."""

from __future__ import annotations

import json
import math
import queue
import shutil
import sqlite3
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import cv2
import numpy as np

_FFMPEG_EXE_CACHE: Optional[str] = None
_FFMPEG_EXE_CHECKED: bool = False


def _find_ffmpeg_exe() -> Optional[str]:
    """Locate an ffmpeg binary once (prefers bundled imageio-ffmpeg, falls back to PATH)."""
    global _FFMPEG_EXE_CACHE, _FFMPEG_EXE_CHECKED
    if _FFMPEG_EXE_CHECKED:
        return _FFMPEG_EXE_CACHE
    _FFMPEG_EXE_CHECKED = True
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            _FFMPEG_EXE_CACHE = str(exe)
            return _FFMPEG_EXE_CACHE
    except Exception:
        pass
    found = shutil.which("ffmpeg")
    if found:
        _FFMPEG_EXE_CACHE = found
    return _FFMPEG_EXE_CACHE

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

# Shared deterministic rare-specimen & watchable-duration policy constants
SHORT_CLIP_THRESHOLD_S: float = 7.5
RARE_LONG_FOLLOW_THRESHOLD_S: float = 8.0
RARE_UNIQUENESS_THRESHOLD: float = 65.0
STANDARD_MAX_RECORD_DURATION_S: float = 16.0
RARE_MAX_RECORD_DURATION_S: float = 28.0
STANDARD_IDLE_GRACE_S: float = 2.3
RARE_EXTRA_IDLE_GRACE_S: float = 1.8

RARE_SPECIMEN_KEYWORDS: tuple[str, ...] = (
    "rotifer",
    "bdelloid",
    "predat",
    "feeding",
    "strike",
    "stentor",
    "paramecium",
    "frontonia",
    "spirostomum",
    "vorticella",
    "pandorina",
    "gonium",
    "volvox",
    "desmid",
    "cosmarium",
    "tardigrade",
    "nematode",
    "amoeba",
    "euglen",
    "colonial",
    "macro_reveal",
    "budding",
    "dividing",
    "conjugat",
    "bilobed",
    "rare_specimen",
)


def _extract_tags_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        return [str(t).strip() for t in raw if str(t).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(t).strip() for t in parsed if str(t).strip()]
            except Exception:
                pass
        return [p.strip() for p in s.split(",") if p.strip()]
    return []


def is_rare_specimen(
    specimen: Any = None,
    *,
    objective: Optional[str] = None,
    um_per_px: float = 0.65,
    taxon_label: Optional[str] = None,
    taxon_group: Optional[str] = None,
    behavior_tags: Any = None,
    agent_notes: Optional[str] = None,
    uniqueness_score: Optional[float] = None,
    starred: Optional[bool] = None,
    equiv_diam_um: Optional[float] = None,
    major_um: Optional[float] = None,
    speed_um_s: Optional[float] = None,
    net_disp_um: Optional[float] = None,
    total_travel_um: Optional[float] = None,
    rel_disp_1s_px: Optional[float] = None,
    area_pulsation_ratio: Optional[float] = None,
    extent_pulsation_ratio: Optional[float] = None,
    focus_score: Optional[float] = None,
    is_static_bg: Optional[bool] = None,
) -> tuple[bool, str]:
    """Deterministic classifier for genuinely rare / high-value living specimens.

    Accepts a live `TrackedMicrobe`, a track/encounter dict, and/or explicit keyword fields.
    Returns `(is_rare: bool, rarity_reason: str)` and rejects audit-flagged artifacts and
    rigid static background debris.
    """
    is_map = isinstance(specimen, Mapping)

    def _get(key: str, default: Any = None) -> Any:
        if specimen is None:
            return default
        if is_map:
            return specimen.get(key, default)
        return getattr(specimen, key, default)

    # 1. Extract tags and guard against audit-flagged artifacts
    raw_tags = behavior_tags if behavior_tags is not None else _get("behavior_tags", None)
    tags_list = _extract_tags_list(raw_tags)
    tags_low = [t.lower() for t in tags_list]
    if any(t.startswith("audit_flagged_") for t in tags_low):
        return False, "artifact_flagged"

    # 2. Guard against static background debris
    static_flag = is_static_bg if is_static_bg is not None else bool(_get("is_static_bg", False))
    if static_flag:
        return False, "static_bg"

    # 3. Extract textual & catalog rarity signals
    obj_str = str(objective if objective is not None else (_get("objective", None) or "10x")).strip().lower()
    lbl = str(taxon_label if taxon_label is not None else (_get("taxon_label", None) or "")).strip()
    grp = str(taxon_group if taxon_group is not None else (_get("taxon_group", None) or "")).strip()
    notes = str(agent_notes if agent_notes is not None else (_get("agent_notes", None) or "")).strip()
    star_v = starred if starred is not None else bool(_get("starred", False))
    uniq_raw = uniqueness_score if uniqueness_score is not None else _get("uniqueness_score", None)

    if star_v:
        return True, "starred"

    if "macro_reveal" in tags_low:
        return True, "macro_reveal"

    # 4. Extract live morphological & kinematic features (works on TrackedMicrobe OR dicts)
    # Extract early so live heuristic taxon guesses (e.g. "Amoeba / Grazer" on 0 um/s brightfield clumps)
    # MUST prove real biological locomotion before hijacking active swimmers as RARE!
    um_px = max(1e-4, float(um_per_px))
    is_live_track = (specimen is not None) and (not is_map) and hasattr(specimen, "hits") and hasattr(specimen, "speed_px_s")

    speed_raw = speed_um_s
    if speed_raw is None:
        speed_raw = _get("speed_um_s", None)
    if speed_raw is None:
        speed_raw = _get("avg_speed_um_s", None)
    if speed_raw is None:
        s_px = _get("speed_px_s", None)
        if s_px is not None:
            speed_raw = float(s_px) * um_px
    speed_val = float(speed_raw or 0.0)

    net_disp_raw = net_disp_um if net_disp_um is not None else _get("net_disp_um", None)
    if net_disp_raw is None and _get("net_disp_px", None) is not None:
        net_disp_raw = float(_get("net_disp_px")) * um_px
    net_disp_early = float(net_disp_raw or 0.0)

    combined_text = " ".join(part for part in (lbl, grp, " ".join(tags_low), notes) if part).lower()
    if combined_text:
        for kw in RARE_SPECIMEN_KEYWORDS:
            if kw in combined_text:
                # On live heuristic tracks, "Amoeba / Grazer" fires on ANY slow irregular biofilm clump (0 um/s):
                # require proven creeping locomotion so static brightfield detritus NEVER hijacks live swimmers!
                if is_live_track and kw == "amoeba":
                    rel_ok = bool(getattr(specimen, "rel_disp_valid", False))
                    min_amoeba_disp = 9.0 if obj_str in ("40x", "100x") else 16.0
                    if not (rel_ok and speed_val >= 2.0 and net_disp_early >= min_amoeba_disp):
                        continue
                return True, f"keyword:{kw}"

    if uniq_raw is not None:
        try:
            uniq_f = float(uniq_raw)
            if uniq_f >= RARE_UNIQUENESS_THRESHOLD:
                return True, f"uniqueness:{uniq_f:.1f}"
        except Exception:
            pass

    diam_raw = equiv_diam_um if equiv_diam_um is not None else _get("equiv_diam_um", None)
    if diam_raw is None:
        area_px_v = _get("area_px", None)
        if area_px_v is not None and float(area_px_v) > 0.0:
            diam_val = 2.0 * math.sqrt(max(1.0, float(area_px_v)) / math.pi) * um_px
        else:
            diam_val = 0.0
    else:
        diam_val = float(diam_raw or 0.0)

    major_raw = major_um if major_um is not None else _get("major_um", None)
    if major_raw is None:
        bbox_v = _get("bbox", None)
        if isinstance(bbox_v, (list, tuple)) and len(bbox_v) >= 4:
            major_val = max(float(bbox_v[2]), float(bbox_v[3])) * um_px
        else:
            major_val = 0.0
    else:
        major_val = float(major_raw or 0.0)

    focus_raw = focus_score if focus_score is not None else _get("focus_score", None)
    if focus_raw is None:
        focus_raw = _get("peak_focus", None)
    focus_val = float(focus_raw or 0.0)

    area_puls_raw = area_pulsation_ratio if area_pulsation_ratio is not None else _get("area_pulsation_ratio", 0.0)
    ext_puls_raw = extent_pulsation_ratio if extent_pulsation_ratio is not None else _get("extent_pulsation_ratio", 0.0)
    area_puls = float(area_puls_raw or 0.0)
    ext_puls = float(ext_puls_raw or 0.0)

    # Telescoping / pulsating anchored rotifer / Vorticella signature:
    # tracker.py reports relative swing `(max - min) / min` (so a 1.24x stretch is 0.24; callers passing >= 1.24 also pass!).
    # Cap wild brightfield biofilm-merge segmentation flickers (area_puls > 3.0 or ext_puls > 2.6) AND reject
    # static background specks on 40x/100x brightfield (require real macroscopic body + clean shape extension!).
    is_static_flag = bool(_get("is_static_bg", False))
    not_flicker = (not is_static_flag) and (area_puls <= 3.0) and (ext_puls <= 2.6)
    is_hm_puls = obj_str in ("40x", "100x")
    if is_hm_puls:
        is_pulsating = not_flicker and (ext_puls >= 0.35)
        size_ok = (diam_val <= 0.0 and major_val <= 0.0) or (diam_val >= 24.0) or (major_val >= 42.0)
        focus_ok = (focus_val <= 0.0) or (focus_val >= 500.0)
    else:
        is_pulsating = not_flicker and (ext_puls >= 0.22) and ((area_puls >= 0.20) or (ext_puls >= 0.28))
        size_ok = (diam_val <= 0.0 and major_val <= 0.0) or (diam_val >= 14.0) or (major_val >= 26.0)
        focus_ok = (focus_val <= 0.0) or (focus_val >= 250.0)
    if is_pulsating and size_ok and focus_ok:
        return True, "pulsating_telescoping"

    # 5. Unusually large genuinely motile macro-swimmer
    speed_raw = speed_um_s
    if speed_raw is None:
        speed_raw = _get("speed_um_s", None)
    if speed_raw is None:
        speed_raw = _get("avg_speed_um_s", None)
    if speed_raw is None:
        s_px = _get("speed_px_s", None)
        if s_px is not None:
            speed_raw = float(s_px) * um_px
    speed_val = float(speed_raw or 0.0)

    net_disp_raw = net_disp_um if net_disp_um is not None else _get("net_disp_um", None)
    if net_disp_raw is None and _get("net_disp_px", None) is not None:
        net_disp_raw = float(_get("net_disp_px")) * um_px

    travel_raw = total_travel_um if total_travel_um is not None else _get("total_travel_um", None)
    if travel_raw is None and _get("total_travel_px", None) is not None:
        travel_raw = float(_get("total_travel_px")) * um_px

    rel_disp_raw = rel_disp_1s_px if rel_disp_1s_px is not None else _get("rel_disp_1s_px", None)

    is_high_mag = obj_str in ("40x", "100x")
    macro_diam_thr = 22.0 if is_high_mag else 42.0
    if diam_val >= macro_diam_thr:
        has_disp_telemetry = (net_disp_raw is not None) or (travel_raw is not None) or (rel_disp_raw is not None)
        net_disp_val = float(net_disp_raw or 0.0)
        travel_val = float(travel_raw or 0.0)
        rel_disp_val = float(rel_disp_raw if (rel_disp_raw is not None and float(rel_disp_raw) >= 0.0) else 0.0)

        # Reject static debris clumps (near-zero speed or zero-active-frames catalog entries)
        is_catalog_row = is_map and ("avg_speed_um_s" in specimen or "ended_at" in specimen)
        if is_catalog_row:
            fc = int(specimen.get("frame_count") or 0)
            af = specimen.get("active_frames")
            active_ok = True if (af is None or fc <= 10) else (int(af) >= 4)
            genuinely_motile = (speed_val >= 5.0) and active_ok
        elif has_disp_telemetry:
            genuinely_motile = (speed_val >= 5.0) and (
                net_disp_val >= 10.0 or travel_val >= 14.0 or rel_disp_val >= 6.0
            )
        else:
            genuinely_motile = speed_val >= 5.0

        if genuinely_motile:
            return True, f"macro_swimmer_{obj_str or '10x'}"

    return False, ""


def is_sharp_giant_flyby(
    specimen: Any = None,
    *,
    objective: Optional[str] = None,
    um_per_px: Optional[float] = None,
) -> bool:
    """Detect whether a track/telemetry dict represents a razor-sharp large swimming organism.

    Used purely for rapid acquisition and exempting genuinely crisp fast giant transits from
    routine short-clip deletion (`>= 0.45 s`), without ever altering objective quality math.
    """
    if specimen is None:
        return False
    is_map = isinstance(specimen, Mapping)

    def _g(key: str, default: Any = None) -> Any:
        return specimen.get(key, default) if is_map else getattr(specimen, key, default)

    if bool(_g("is_static_bg", False)):
        return False
    tags_low = [t.lower() for t in _extract_tags_list(_g("behavior_tags", None))]
    if any(t.startswith("audit_flagged_") for t in tags_low):
        return False
    if float(_g("area_pulsation_ratio", 0.0) or 0.0) >= 3.5:
        return False

    obj_str = str(objective if objective is not None else (_g("objective", None) or "10x")).strip().lower()
    is_hm = obj_str in ("40x", "100x")
    if um_per_px is not None and float(um_per_px) > 0.0:
        um_px = float(um_per_px)
    else:
        um_px = 0.16 if is_hm else (1.62 if obj_str == "4x" else 0.65)

    diam_raw = _g("equiv_diam_um", None)
    if diam_raw is not None and float(diam_raw) > 0.0:
        diam_um = float(diam_raw)
    else:
        area_px_v = float(_g("area_px", 0.0) or 0.0)
        diam_um = (2.0 * math.sqrt(max(1.0, area_px_v) / math.pi) * um_px) if area_px_v > 0.0 else 0.0

    major_raw = _g("major_um", None)
    if major_raw is not None and float(major_raw) > 0.0:
        major_um = float(major_raw)
    else:
        bbox_v = _g("bbox", None)
        major_um = (max(float(bbox_v[2]), float(bbox_v[3])) * um_px) if (isinstance(bbox_v, (list, tuple)) and len(bbox_v) >= 4) else 0.0

    foc = float(_g("focus_score", None) or _g("peak_focus", 0.0) or 0.0)
    spd_raw = _g("speed_um_s", None)
    if spd_raw is None:
        spd_raw = _g("avg_speed_um_s", None)
    if spd_raw is None and _g("speed_px_s", None) is not None:
        spd_raw = float(_g("speed_px_s")) * um_px
    spd_um = float(spd_raw or 0.0)

    disp_raw = _g("net_disp_um", None)
    if disp_raw is None and _g("net_disp_px", None) is not None:
        disp_raw = float(_g("net_disp_px")) * um_px
    disp_um = float(disp_raw or 0.0)

    trav_raw = _g("total_travel_um", None)
    if trav_raw is None and _g("total_travel_px", None) is not None:
        trav_raw = float(_g("total_travel_px")) * um_px
    trav_um = float(trav_raw or 0.0)

    if is_hm:
        size_ok = (diam_um >= 14.0) or (major_um >= 22.0)
        focus_ok = foc >= 1200.0
        fast_disp_min = max(5.0, 0.30 * diam_um)
        slow_disp_min = max(12.0, 0.48 * diam_um)
        motion_ok = (
            (spd_um >= 12.0 and (disp_um >= fast_disp_min or (trav_um >= max(8.0, 0.45 * diam_um) and disp_um >= max(4.0, 0.22 * diam_um))))
            or (spd_um >= 6.0 and disp_um >= slow_disp_min)
        )
    else:
        size_ok = (diam_um >= 40.0) or (major_um >= 72.0 and diam_um >= 24.0)
        focus_ok = foc >= 2400.0
        straight_ok = (trav_um < 60.0) or (disp_um >= 0.16 * trav_um)
        motion_ok = straight_ok and (
            (spd_um >= 22.0 and disp_um >= 18.0 and trav_um >= 24.0)
            or (spd_um >= 12.0 and disp_um >= 28.0)
        )
    return bool(size_ok and focus_ok and motion_ok)


def apply_short_clip_penalty(
    quality_score: float,
    encounter: Mapping[str, Any],
    *,
    short_threshold_s: float = SHORT_CLIP_THRESHOLD_S,
    uniqueness_score: Optional[float] = None,
    raw_craft_score: Optional[float] = None,
) -> tuple[float, bool, str]:
    """Demote routine clips shorter than `short_threshold_s` (default 7.5 s) while exempting
    genuinely rare specimens (`is_rare_specimen`, `uniqueness >= 65`, `starred`, `macro_reveal`)
    and rewarding longer >= 8 s rare documentary follows even higher.

    Returns `(adjusted_quality, is_rare, reason)`.
    """
    q = float(quality_score or 0.0)
    tags_low = [t.lower() for t in _extract_tags_list(encounter.get("behavior_tags"))]
    if any(t.startswith("audit_flagged_") for t in tags_low):
        return round(min(q, 15.0), 1), False, "artifact_capped"

    rc = float(
        raw_craft_score
        if raw_craft_score is not None
        else (encounter.get("raw_craft_score") if encounter.get("raw_craft_score") is not None else q)
    )
    if q <= 22.0 or rc <= 22.0:
        return round(q, 1), False, "low_craft_preserved"

    dur = max(0.0, float(encounter.get("duration_s") or 0.0))
    is_rare, rare_reason = is_rare_specimen(encounter, uniqueness_score=uniqueness_score)
    if is_rare:
        if dur >= RARE_LONG_FOLLOW_THRESHOLD_S and rc > 35.0:
            long_rare_bonus = 2.1 + 0.9 * float(
                np.clip((dur - RARE_LONG_FOLLOW_THRESHOLD_S) / 14.0, 0.0, 1.0)
            )
            adj = float(np.clip(q + long_rare_bonus, 22.0, 99.5))
            return round(adj, 1), True, f"rare_long_bonus:{rare_reason}"
        return round(float(np.clip(q, 0.0, 99.5)), 1), True, f"rare_exempt:{rare_reason}"

    if dur < float(short_threshold_s):
        short_frac = float(np.clip((float(short_threshold_s) - dur) / max(0.5, float(short_threshold_s)), 0.0, 1.0))
        sf_pow = short_frac ** 0.75
        # Monotonic in both duration and base quality: demotes routine <7.5s clips firmly
        # so short routine snippets cannot crowd >=7.5s watchable arcs at the top of rankings.
        base_pen = 9.0 * sf_pow
        crowd_pen = max(0.0, (q - 62.5) * 0.55) * sf_pow
        adj = max(16.0, q - (base_pen + crowd_pen))
        return round(adj, 1), False, f"short_common_penalty:{dur:.1f}s"

    if rc > 35.0:
        watchable_bonus = 2.0 + 1.5 * float(
            np.clip((dur - float(short_threshold_s)) / 8.5, 0.0, 1.0)
        )
        adj = float(np.clip(q + watchable_bonus, 22.0, 99.5))
        return round(adj, 1), False, "watchable_arc_bonus"

    return round(float(np.clip(q, 0.0, 99.5)), 1), False, "low_craft_no_bonus"


def compute_quality_score(
    encounter: Mapping[str, Any],
    *,
    base_quality: Optional[float] = None,
    short_threshold_s: float = SHORT_CLIP_THRESHOLD_S,
) -> float:
    """Compute final duration- and rarity-calibrated quality score (0-100) for an encounter dict."""
    q0 = float(
        base_quality
        if base_quality is not None
        else (
            encounter.get("quality_score")
            if encounter.get("quality_score") is not None
            else (encounter.get("raw_craft_score") or 0.0)
        )
    )
    adj_q, _is_rare, _reason = apply_short_clip_penalty(
        q0,
        encounter,
        short_threshold_s=short_threshold_s,
        uniqueness_score=encounter.get("uniqueness_score"),
        raw_craft_score=encounter.get("raw_craft_score"),
    )
    return adj_q


def verify_clip_living_motion(video_path: Path) -> tuple[bool, float, int]:
    """Pixel-level pre-save verifier that catches static-debris clips fooled by Z-step or stage rigid shifts.

    Decodes frames sequentially (immune to unindexed VP80/WebM CAP_PROP_FRAME_COUNT=0 or bad seeks) and
    compares 5 temporal anchor points (~15%, 34%, 50%, 67%, 85%) after global rigid phase-correlation
    alignment: returns (has_living_motion, worst_aligned_ncc, max_moving_blob_px).
    A static debris scene shifted rigidly by 4-5% aligns to NCC >= 0.86 across ALL pairs with near-zero
    moving blob area, whereas a real living swimmer (even one that crosses briefly and exits) leaves
    a crisp moving silhouette in at least one pair!
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return True, 0.0, 999
    w_s, h_s = 480, 270
    thumbs: list[np.ndarray] = []
    stride = 1
    idx = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if (idx % stride) == 0:
                g = cv2.cvtColor(
                    cv2.resize(fr, (w_s, h_s), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                ).astype(np.float32)
                thumbs.append(g[36:234, 16:464])
                if len(thumbs) >= 64:
                    thumbs = thumbs[::2]
                    stride *= 2
            idx += 1
    finally:
        cap.release()

    if len(thumbs) < 6:
        return True, 0.0, 999

    n_t = len(thumbs)
    r0 = thumbs[max(0, int(round((n_t - 1) * 0.15)))]
    r1 = thumbs[max(0, int(round((n_t - 1) * 0.34)))]
    r2 = thumbs[max(0, int(round((n_t - 1) * 0.50)))]
    r3 = thumbs[max(0, int(round((n_t - 1) * 0.67)))]
    r4 = thumbs[min(n_t - 1, int(round((n_t - 1) * 0.85)))]
    if float(np.std(r0)) < 1.5 or float(np.std(r4)) < 1.5:
        return True, 0.0, 999

    win = cv2.createHanningWindow((r0.shape[1], r0.shape[0]), cv2.CV_32F)

    def _pair_check(roi_a: np.ndarray, roi_b: np.ndarray) -> tuple[float, int]:
        hp_a = roi_a - cv2.GaussianBlur(roi_a, (21, 21), 0)
        hp_b = roi_b - cv2.GaussianBlur(roi_b, (21, 21), 0)
        (dx, dy), _resp = cv2.phaseCorrelate(hp_a * win, hp_b * win)
        dx = float(np.clip(dx, -64.0, 64.0))
        dy = float(np.clip(dy, -48.0, 48.0))
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        warped_a = cv2.warpAffine(roi_a, M, (roi_a.shape[1], roi_a.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mx = min(80, max(16, int(math.ceil(abs(dx))) + 8))
        my = min(56, max(14, int(math.ceil(abs(dy))) + 8))
        ca = warped_a[my:-my, mx:-mx]
        cb = roi_b[my:-my, mx:-mx]
        if ca.size < 400 or float(np.std(ca)) < 1.0 or float(np.std(cb)) < 1.0:
            return 0.0, 999
        ca_z = ca - float(np.median(ca))
        cb_z = cb - float(np.median(cb))
        denom = float(np.linalg.norm(ca_z) * np.linalg.norm(cb_z))
        ncc_v = float(np.sum(ca_z * cb_z) / max(denom, 1e-6))
        diff = np.abs(cv2.GaussianBlur(cb_z, (3, 3), 0) - cv2.GaussianBlur(ca_z, (3, 3), 0))
        thr = max(22.0, float(np.percentile(diff, 98.5)) * 0.55)
        mask = (diff >= thr).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        n_l, _lb, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        m_blob = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_l)), default=0)
        return ncc_v, m_blob

    pairs: list[tuple[np.ndarray, np.ndarray]] = [(r0, r4)]
    if float(np.std(r2)) >= 1.5:
        pairs.extend([(r0, r2), (r2, r4)])
    if float(np.std(r1)) >= 1.5 and float(np.std(r3)) >= 1.5:
        pairs.append((r1, r3))

    ncc_vals: list[float] = []
    blob_vals: list[int] = []
    for pa, pb in pairs:
        nv, bv = _pair_check(pa, pb)
        ncc_vals.append(nv)
        blob_vals.append(bv)

    min_ncc = float(min(ncc_vals))
    max_blob = int(max(blob_vals))
    # Reject BOTH pure static rigid scenes (blob < 28) AND static starfields with only tiny unresolvable <78px specks!
    is_static_rigid = (min_ncc >= 0.86 and max_blob < 28) or (min_ncc >= 0.92 and max_blob < 78)
    return (not is_static_rigid), round(min_ncc, 3), int(max_blob)


def compute_macro_reveal_focus(bgr: np.ndarray) -> float:
    """Fast (<1.5 ms) full-FOV optical sharpness metric tailored for macro reveal pans & Z-glides.

    Works consistently across darkfield, brightfield, and raw_wb even when a giant organism
    (desmid, filamentous alga, rotifer, or colony) fills 80-100% of the 40x field of view.
    """
    if bgr is None or bgr.size == 0:
        return 0.0
    h, w = bgr.shape[:2]
    x0, x1 = int(w * 0.08), max(int(w * 0.08) + 16, int(w * 0.92))
    y0, y1 = int(h * 0.08), max(int(h * 0.08) + 16, int(h * 0.92))
    roi = bgr[y0:min(h, y1), x0:min(w, x1)]
    if roi.size == 0:
        roi = bgr
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Light denoise suppresses single-pixel ISO snow while preserving genuine optical edges
    smooth = cv2.GaussianBlur(small, (3, 3), 0.8)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    g2 = gx * gx + gy * gy
    flat = np.sort(g2.ravel())
    n = len(flat)
    if n < 32:
        return 0.0
    lo_i = int(n * 0.84)
    hi_i = max(lo_i + 4, int(n * 0.995))
    top_mean = float(np.mean(flat[lo_i:hi_i]))
    overall_mean = float(np.mean(flat[:hi_i]))
    return round(max(0.0, 0.65 * top_mean + 0.35 * overall_mean), 1)


def save_macro_reveal_stills(
    bgr: np.ndarray,
    best_frame_path: Optional[Path],
    best_crop_path: Optional[Path],
    still_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> None:
    """Write full-resolution best_frame.jpg and a crisp 16:9 center-focused best_crop.jpg."""
    if bgr is None or bgr.size == 0:
        return
    save_img = bgr
    if still_fn is not None:
        try:
            enh = still_fn(save_img)
            if enh is not None and enh.shape[:2] == save_img.shape[:2]:
                save_img = enh
        except Exception:
            pass
    if best_frame_path is not None:
        cv2.imwrite(str(best_frame_path), save_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if best_crop_path is not None:
        h, w = save_img.shape[:2]
        # Clean 16:9 center-focused thumbnail (1280x720 on native 1920x1080 sensor frames)
        cw = max(160, int(round(w * (2.0 / 3.0))) & ~1)
        ch = max(90, int(round(cw * 9.0 / 16.0)) & ~1)
        if ch > h:
            ch = max(2, h & ~1)
            cw = max(2, min(w & ~1, int(round(ch * 16.0 / 9.0)) & ~1))
        if cw > w:
            cw = max(2, w & ~1)
            ch = max(2, min(h & ~1, int(round(cw * 9.0 / 16.0)) & ~1))
        x0 = max(0, (w - cw) // 2)
        y0 = max(0, (h - ch) // 2)
        crop = save_img[y0 : y0 + ch, x0 : x0 + cw]
        if crop.size > 0:
            cv2.imwrite(str(best_crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def grade_macro_reveal_clip(
    video_path: Path,
    peak_focus: float,
    med_focus: float,
    duration_s: float,
    enc_w: int,
    fallback_smoothness: float = 95.0,
) -> dict:
    """Compute honest cinema smoothness and craft quality score (0..100) for an intentional macro reveal clip."""
    from app.vision.stabilizer import analyze_video_smoothness

    sm_score = float(fallback_smoothness)
    max_step_px = 0.0
    vid_w = int(enc_w or 0)
    try:
        sm_res = analyze_video_smoothness(video_path)
        if sm_res.get("ok"):
            sm_score = float(sm_res.get("smoothness_score", sm_score))
            max_step_px = float(sm_res.get("max_step_px", 0.0) or 0.0)
    except Exception:
        pass
    if vid_w <= 0 and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            cap.release()

    sm = float(np.clip(sm_score, 0.0, 100.0))
    eff_focus = max(float(peak_focus or 0.0), float(med_focus or 0.0) * 1.15)
    stab_pts = 32.0 * ((sm / 100.0) ** 1.15)
    sharp_pts = 34.0 * float(
        np.clip(
            (math.log1p(max(0.0, eff_focus)) - math.log1p(120.0))
            / (math.log1p(14000.0) - math.log1p(120.0)),
            0.0,
            1.0,
        )
    )
    dur_pts = 18.0 * float(np.clip((float(duration_s) - 1.5) / 6.5, 0.25, 1.0))
    res_pts = 16.0 if vid_w >= 1900 else (12.5 if vid_w >= 1200 else 9.0)
    if eff_focus < 10.0:
        quality = float(np.clip(0.5 * (stab_pts + dur_pts + res_pts), 18.0, 45.0))
    else:
        quality = float(np.clip(stab_pts + sharp_pts + dur_pts + res_pts, 28.0, 96.0))
    return {
        "ok": True,
        "quality_score": round(quality, 1),
        "smoothness_score": round(sm, 1),
        "max_step_px": round(max_step_px, 2),
        "mode": "macro_reveal",
        "subscores": {
            "stab": round(stab_pts, 1),
            "sharp": round(sharp_pts, 1),
            "dur": round(dur_pts, 1),
            "res": round(res_pts, 1),
        },
    }


class EncounterCatalog:
    """Thread-safe SQLite catalog storing microbe encounters, thumbnails, metrics, and agent tags."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.encounters_dir = self.data_dir / "encounters"
        self.db_path = self.data_dir / "catalog.db"
        self._lock = threading.RLock()
        self._transcode_lock = threading.Lock()
        self._web_locks_guard = threading.Lock()
        self._web_locks: dict[str, threading.Lock] = {}
        self._web_queue: queue.Queue[str] = queue.Queue()
        self._web_queued: set[str] = set()
        self._web_worker_started = False
        self.encounters_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS encounters (
                    id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    objective TEXT DEFAULT '10x',
                    track_id INTEGER,
                    duration_s REAL DEFAULT 0.0,
                    frame_count INTEGER DEFAULT 0,
                    peak_focus REAL DEFAULT 0.0,
                    avg_speed_um_s REAL DEFAULT 0.0,
                    equiv_diam_um REAL DEFAULT 0.0,
                    quality_score REAL DEFAULT 0.0,
                    raw_craft_score REAL DEFAULT NULL,
                    uniqueness_score REAL DEFAULT 50.0,
                    visual_sig TEXT DEFAULT '',
                    sharp_frames INTEGER DEFAULT 0,
                    active_frames INTEGER DEFAULT 0,
                    max_sharp_microbes INTEGER DEFAULT 1,
                    multi_frames INTEGER DEFAULT 0,
                    interaction_events INTEGER DEFAULT 0,
                    starred INTEGER DEFAULT 0,
                    smoothness_score REAL DEFAULT 100.0,
                    stabilized INTEGER DEFAULT 0,
                    taxon_label TEXT DEFAULT 'Unclassified',
                    taxon_confidence REAL DEFAULT 0.0,
                    behavior_tags TEXT DEFAULT '[]',
                    agent_notes TEXT DEFAULT '',
                    video_path TEXT,
                    best_frame_path TEXT,
                    best_crop_path TEXT,
                    telemetry_path TEXT
                )
                """
            )
            # Safe forward migration for existing catalog.db files
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(encounters)").fetchall()}
            if "sharp_frames" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN sharp_frames INTEGER DEFAULT 0")
            if "active_frames" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN active_frames INTEGER DEFAULT 0")
            if "max_sharp_microbes" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN max_sharp_microbes INTEGER DEFAULT 1")
            if "multi_frames" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN multi_frames INTEGER DEFAULT 0")
            if "interaction_events" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN interaction_events INTEGER DEFAULT 0")
            if "starred" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN starred INTEGER DEFAULT 0")
            if "smoothness_score" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN smoothness_score REAL DEFAULT 100.0")
            if "stabilized" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN stabilized INTEGER DEFAULT 0")
            if "raw_craft_score" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN raw_craft_score REAL DEFAULT NULL")
                conn.execute("UPDATE encounters SET raw_craft_score = quality_score WHERE raw_craft_score IS NULL")
            if "uniqueness_score" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN uniqueness_score REAL DEFAULT 50.0")
            if "visual_sig" not in cols:
                conn.execute("ALTER TABLE encounters ADD COLUMN visual_sig TEXT DEFAULT ''")
            conn.commit()

    def create_encounter(
        self,
        enc_id: str,
        started_at: str,
        objective: str,
        track_id: int,
        video_path: str,
        best_frame_path: str,
        best_crop_path: str,
        telemetry_path: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO encounters
                (id, started_at, objective, track_id, video_path, best_frame_path, best_crop_path, telemetry_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (enc_id, started_at, objective, track_id, video_path, best_frame_path, best_crop_path, telemetry_path),
            )
            conn.commit()

    def finish_encounter(
        self,
        enc_id: str,
        ended_at: str,
        duration_s: float,
        frame_count: int,
        peak_focus: float,
        avg_speed_um_s: float,
        equiv_diam_um: float,
        quality_score: float,
        sharp_frames: int = 0,
        active_frames: int = 0,
        max_sharp_microbes: int = 1,
        multi_frames: int = 0,
        interaction_events: int = 0,
        behavior_tags: Optional[list[str]] = None,
        smoothness_score: float = 100.0,
        stabilized: bool = False,
    ) -> None:
        with self._lock, self._connect() as conn:
            if behavior_tags is not None:
                conn.execute(
                    """
                    UPDATE encounters
                    SET ended_at = ?, duration_s = ?, frame_count = ?, peak_focus = ?,
                        avg_speed_um_s = ?, equiv_diam_um = ?, quality_score = ?, raw_craft_score = ?,
                        sharp_frames = ?, active_frames = ?,
                        max_sharp_microbes = ?, multi_frames = ?, interaction_events = ?,
                        smoothness_score = ?, stabilized = ?,
                        behavior_tags = ?
                    WHERE id = ?
                    """,
                    (
                        ended_at,
                        round(duration_s, 2),
                        int(frame_count),
                        round(peak_focus, 1),
                        round(avg_speed_um_s, 1),
                        round(equiv_diam_um, 1),
                        round(quality_score, 3),
                        round(quality_score, 3),
                        int(sharp_frames),
                        int(active_frames),
                        int(max_sharp_microbes),
                        int(multi_frames),
                        int(interaction_events),
                        round(float(smoothness_score), 1),
                        1 if stabilized else 0,
                        json.dumps(behavior_tags),
                        enc_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE encounters
                    SET ended_at = ?, duration_s = ?, frame_count = ?, peak_focus = ?,
                        avg_speed_um_s = ?, equiv_diam_um = ?, quality_score = ?, raw_craft_score = ?,
                        sharp_frames = ?, active_frames = ?,
                        max_sharp_microbes = ?, multi_frames = ?, interaction_events = ?,
                        smoothness_score = ?, stabilized = ?
                    WHERE id = ?
                    """,
                    (
                        ended_at,
                        round(duration_s, 2),
                        int(frame_count),
                        round(peak_focus, 1),
                        round(avg_speed_um_s, 1),
                        round(equiv_diam_um, 1),
                        round(quality_score, 3),
                        round(quality_score, 3),
                        int(sharp_frames),
                        int(active_frames),
                        int(max_sharp_microbes),
                        int(multi_frames),
                        int(interaction_events),
                        round(float(smoothness_score), 1),
                        1 if stabilized else 0,
                        enc_id,
                    ),
                )
            conn.commit()
        try:
            self.recalibrate_quality_scores()
        except Exception:
            pass

    def stabilize_encounter(
        self,
        enc_id: str,
        force: bool = True,
        trigger_below: float = 88.0,
    ) -> Optional[dict]:
        """Run cinema trajectory stabilization on an existing catalog clip & update its smoothness/quality."""
        from app.vision.stabilizer import stabilize_video_file

        enc = self.get_encounter(enc_id)
        if not enc or not enc.get("video_path"):
            return None
        vp = Path(enc["video_path"])
        if not vp.exists():
            alt = vp.with_suffix(".webm")
            if alt.exists():
                vp = alt
            else:
                return None

        res = stabilize_video_file(vp, trigger_below=trigger_below, force=force)
        sm_before = float(res.get("smoothness_before", enc.get("smoothness_score", 100.0)))
        sm_after = float(res.get("smoothness_after", sm_before))
        did_stab = bool(res.get("stabilized", False)) or bool(enc.get("stabilized", False))
        # Adjust stored quality score honestly for the smoothness delta
        old_q = float(enc.get("quality_score", 0.0))
        old_sf = 0.55 + 0.45 * (max(0.0, min(100.0, float(enc.get("smoothness_score", sm_before)))) / 100.0)
        new_sf = 0.55 + 0.45 * (max(0.0, min(100.0, sm_after)) / 100.0)
        new_q = min(100.0, round(old_q * (new_sf / max(0.35, old_sf)), 3))

        tags = list(enc.get("behavior_tags") or [])
        if did_stab and "stabilized" not in tags:
            tags.append("stabilized")
        if sm_after >= 86.0 and "cinema_smooth" not in tags:
            tags.append("cinema_smooth")
        elif sm_after < 86.0 and "cinema_smooth" in tags:
            tags.remove("cinema_smooth")

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE encounters
                SET smoothness_score = ?, stabilized = ?, quality_score = ?, raw_craft_score = ?, behavior_tags = ?
                WHERE id = ?
                """,
                (round(sm_after, 1), 1 if did_stab else 0, new_q, new_q, json.dumps(tags), enc_id),
            )
            conn.commit()
        try:
            self.recalibrate_quality_scores()
        except Exception:
            pass
        return {"encounter": self.get_encounter(enc_id), "stabilizer": res}

    def regrade_encounter(self, enc_id: str, recalibrate: bool = True) -> Optional[dict]:
        """Re-compute unified pixel-space quality & smoothness directly from the clip video file."""
        from app.vision.stabilizer import grade_clip_video_quality

        enc = self.get_encounter(enc_id)
        if not enc or not enc.get("video_path"):
            return None
        vp = Path(enc["video_path"])
        if not vp.exists():
            alt = vp.with_suffix(".webm")
            if alt.exists():
                vp = alt
            else:
                return None

        tags = list(enc.get("behavior_tags") or [])
        old_q = float(enc.get("quality_score") or 0.0)
        old_s = float(enc.get("smoothness_score") if enc.get("smoothness_score") is not None else 100.0)
        if "macro_reveal" in tags:
            res = grade_macro_reveal_clip(
                vp,
                peak_focus=float(enc.get("peak_focus") or 0.0),
                med_focus=float(enc.get("peak_focus") or 0.0) * 0.8,
                duration_s=float(enc.get("duration_s") or 0.0),
                enc_w=0,
                fallback_smoothness=old_s,
            )
            new_q = float(res["quality_score"])
            new_s = float(res["smoothness_score"])
            new_max_sharp = max(1, int(enc.get("max_sharp_microbes") or 1))
            new_tags = list(tags)
        else:
            hint_tripod = ("cinema_tripod_fixed" in tags) or ("tripod_locked" in tags)
            res = grade_clip_video_quality(vp, is_tripod_hint=hint_tripod)
            if not res.get("ok"):
                return None
            new_q = float(res["quality_score"])
            new_s = float(res["smoothness_score"])
            # Audit-flagged artifact clips (e.g. stage-pan) ALWAYS stay capped <= 15.0 so they sink cleanly to the bottom!
            if any(str(t).startswith("audit_flagged_") for t in tags):
                new_q = min(new_q, 15.0)
                new_s = min(new_s, 35.0)
            # Sync max_sharp_microbes & Nx_in_focus tags strictly to verified moving-only living_count
            # (never let shimmering static biofilm clumps fake 7x LIVE when only 1-2 organisms moved!)
            living_cnt = res.get("living_count")
            new_max_sharp = int(enc.get("max_sharp_microbes") or 0)
            new_tags = list(tags)
            if living_cnt is not None:
                new_max_sharp = max(0, int(living_cnt))
                new_tags = [t for t in new_tags if not str(t).endswith("x_in_focus")]
                if new_max_sharp >= 2:
                    new_tags.append(f"{new_max_sharp}x_in_focus")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE encounters
                SET quality_score = ?, raw_craft_score = ?, smoothness_score = ?, max_sharp_microbes = ?, behavior_tags = ?
                WHERE id = ?
                """,
                (round(new_q, 1), round(new_q, 1), round(new_s, 1), new_max_sharp, json.dumps(new_tags), enc_id),
            )
            conn.commit()
        if recalibrate:
            try:
                self.recalibrate_quality_scores()
            except Exception:
                pass
        updated_enc = self.get_encounter(enc_id)
        final_q = float((updated_enc or {}).get("quality_score", new_q))
        return {
            "id": enc_id,
            "quality_before": round(old_q, 1),
            "quality_after": round(final_q, 1),
            "raw_craft_after": round(new_q, 1),
            "uniqueness_after": round(float((updated_enc or {}).get("uniqueness_score", 50.0)), 1),
            "smoothness_before": round(old_s, 1),
            "smoothness_after": round(new_s, 1),
            "grade": res,
            "encounter": updated_enc,
        }

    def recalibrate_quality_scores(
        self,
        skip_active_id: Optional[str] = None,
        extract_missing_sigs: bool = True,
    ) -> dict:
        """Continuously recalibrate corpus-relative uniqueness & non-saturating quality scores (<30 ms)."""
        from app.vision.quality_ranker import recalibrate_encounters_corpus

        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM encounters WHERE ended_at IS NOT NULL OR quality_score > 0").fetchall()
            items = [self._row_to_dict(r) for r in rows if (not skip_active_id or str(r["id"]) != skip_active_id)]
            if not items:
                return {"calibrated_count": 0}
            scored = recalibrate_encounters_corpus(items, extract_missing_sigs=extract_missing_sigs)
            items_by_id = {str(it["id"]): it for it in items}
            updates = []
            for eid, vals in scored.items():
                enc_item = items_by_id.get(eid)
                final_q = float(vals["quality_score"])
                if enc_item is not None:
                    final_q, _is_rare, _reason = apply_short_clip_penalty(
                        final_q,
                        enc_item,
                        uniqueness_score=float(vals["uniqueness_score"]),
                        raw_craft_score=float(vals["raw_craft_score"]),
                    )
                    vals["quality_score"] = final_q
                updates.append(
                    (
                        vals["quality_score"],
                        vals["raw_craft_score"],
                        vals["uniqueness_score"],
                        vals["visual_sig"],
                        eid,
                    )
                )
            conn.executemany(
                """
                UPDATE encounters
                SET quality_score = ?, raw_craft_score = ?, uniqueness_score = ?, visual_sig = ?
                WHERE id = ?
                """,
                updates,
            )
            conn.commit()
        qs = sorted(v["quality_score"] for v in scored.values())
        return {
            "calibrated_count": len(updates),
            "median_quality": qs[len(qs) // 2] if qs else 0.0,
            "top_quality": qs[-1] if qs else 0.0,
        }

    def regrade_all_encounters(
        self,
        skip_active_id: Optional[str] = None,
        only_ids: Optional[list[str]] = None,
    ) -> dict:
        """Re-grade encounter clips in catalog.db (all or a targeted subset) using unified pixel-space scoring."""
        all_encs = self.list_encounters(limit=500)
        allow_set = {str(x) for x in only_ids if x} if only_ids is not None else None
        updated: list[dict] = []
        skipped: list[str] = []
        for enc in all_encs:
            eid = enc["id"]
            if allow_set is not None and eid not in allow_set:
                continue
            if skip_active_id and eid == skip_active_id:
                skipped.append(eid)
                continue
            r = self.regrade_encounter(eid, recalibrate=False)
            if r is not None:
                updated.append(
                    {
                        "id": eid,
                        "taxon_label": enc.get("taxon_label", "Unclassified"),
                        "starred": bool(enc.get("starred", False)),
                        "quality_before": r["quality_before"],
                        "quality_after": r["quality_after"],
                        "smoothness_before": r["smoothness_before"],
                        "smoothness_after": r["smoothness_after"],
                        "mode": r["grade"].get("mode", ""),
                        "subscores": r["grade"].get("subscores", {}),
                    }
                )
            else:
                skipped.append(eid)
        try:
            self.recalibrate_quality_scores(skip_active_id=skip_active_id)
            for item in updated:
                refreshed = self.get_encounter(item["id"])
                if refreshed:
                    item["quality_after"] = round(float(refreshed.get("quality_score") or item["quality_after"]), 1)
                    item["uniqueness_after"] = round(float(refreshed.get("uniqueness_score") or 50.0), 1)
        except Exception:
            pass
        updated.sort(key=lambda x: x["quality_after"], reverse=True)
        return {
            "regraded_count": len(updated),
            "skipped_count": len(skipped),
            "skipped_ids": skipped,
            "results": updated,
        }

    def annotate_encounter(
        self,
        enc_id: str,
        taxon_label: Optional[str] = None,
        taxon_confidence: Optional[float] = None,
        behavior_tags: Optional[list[str]] = None,
        agent_notes: Optional[str] = None,
    ) -> Optional[dict]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM encounters WHERE id = ?", (enc_id,)).fetchone()
            if row is None:
                return None
            new_taxon = taxon_label if taxon_label is not None else row["taxon_label"]
            new_conf = float(taxon_confidence) if taxon_confidence is not None else row["taxon_confidence"]
            new_tags = json.dumps(behavior_tags) if behavior_tags is not None else row["behavior_tags"]
            new_notes = agent_notes if agent_notes is not None else row["agent_notes"]
            conn.execute(
                """
                UPDATE encounters
                SET taxon_label = ?, taxon_confidence = ?, behavior_tags = ?, agent_notes = ?
                WHERE id = ?
                """,
                (new_taxon, new_conf, new_tags, new_notes, enc_id),
            )
            conn.commit()
        try:
            self.recalibrate_quality_scores()
        except Exception:
            pass
        return self.get_encounter(enc_id)

    def star_encounter(self, enc_id: str, starred: bool) -> Optional[dict]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM encounters WHERE id = ?", (enc_id,)).fetchone()
            if row is None:
                return None
            conn.execute("UPDATE encounters SET starred = ? WHERE id = ?", (1 if starred else 0, enc_id))
            conn.commit()
        try:
            self.recalibrate_quality_scores()
        except Exception:
            pass
        return self.get_encounter(enc_id)

    def delete_encounter(self, enc_id: str, *, recalibrate: bool = True) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM encounters WHERE id = ?", (enc_id,)).fetchone()
            if row is None:
                return False
            video_path = row["video_path"]
            conn.execute("DELETE FROM encounters WHERE id = ?", (enc_id,))
            conn.commit()
        # Clean up disk folder safely (only if inside self.encounters_dir)
        try:
            enc_dir = self.encounters_dir / enc_id
            if enc_dir.exists() and enc_dir.is_dir():
                shutil.rmtree(enc_dir, ignore_errors=True)
            elif video_path:
                vp = Path(video_path)
                if vp.parent.parent.resolve() == self.encounters_dir.resolve():
                    shutil.rmtree(vp.parent, ignore_errors=True)
        except Exception:
            pass
        if recalibrate:
            try:
                self.recalibrate_quality_scores()
            except Exception:
                pass
        return True

    def get_disk_health(self, min_free_gb: float = 15.0) -> dict:
        """Inspect host volume free space and catalog footprint."""
        target = self.data_dir if self.data_dir.exists() else self.data_dir.parent
        du = shutil.disk_usage(str(target))
        free_gb = float(du.free) / (1024.0 ** 3)
        total_gb = float(du.total) / (1024.0 ** 3)
        data_bytes = 0
        try:
            if self.data_dir.exists():
                for fp in self.data_dir.rglob("*"):
                    if fp.is_file():
                        data_bytes += fp.stat().st_size
        except Exception:
            pass
        min_req = max(1.0, float(min_free_gb))
        return {
            "free_gb": round(free_gb, 2),
            "total_gb": round(total_gb, 2),
            "data_dir_gb": round(float(data_bytes) / (1024.0 ** 3), 2),
            "min_free_gb": round(min_req, 2),
            "low_disk_guard_active": bool(free_gb < min_req),
        }

    def prune_unattended_low_quality(
        self,
        max_quality: float = 40.0,
        min_age_hours: float = 6.0,
        max_delete_per_run: int = 50,
    ) -> dict:
        """Prune old unstarred low-quality clips while strictly sparing rare/Tier-S/giant_flyby biology."""
        protected_tags = frozenset(
            {"predation", "feeding", "rotifer_present", "cell_division", "conjugation"}
        )
        now_wall = time.time()
        min_age_s = max(0.0, float(min_age_hours) * 3600.0)
        cap_n = max(1, int(max_delete_per_run))

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, started_at, quality_score, raw_craft_score, behavior_tags
                FROM encounters
                WHERE COALESCE(starred, 0) = 0
                  AND COALESCE(quality_score, 0.0) < ?
                ORDER BY started_at ASC
                """,
                (float(max_quality),),
            ).fetchall()

        candidates: list[str] = []
        for r in rows:
            if len(candidates) >= cap_n:
                break
            started_raw = str(r["started_at"] or "").strip()
            if not started_raw:
                continue
            try:
                started_ts = datetime.fromisoformat(started_raw).timestamp()
            except Exception:
                continue
            if (now_wall - started_ts) < min_age_s:
                continue
            try:
                tags = {str(t).strip().lower() for t in json.loads(r["behavior_tags"] or "[]")}
            except Exception:
                tags = set()
            if tags & protected_tags:
                continue
            rc = float(r["raw_craft_score"] if r["raw_craft_score"] is not None else (r["quality_score"] or 0.0))
            if "giant_flyby" in tags and rc >= 70.0:
                continue
            candidates.append(str(r["id"]))

        deleted: list[str] = []
        freed_bytes = 0
        for eid in candidates:
            enc_dir = self.encounters_dir / eid
            dir_bytes = 0
            try:
                if enc_dir.exists() and enc_dir.is_dir():
                    for fp in enc_dir.rglob("*"):
                        if fp.is_file():
                            dir_bytes += fp.stat().st_size
            except Exception:
                dir_bytes = 0
            if self.delete_encounter(eid, recalibrate=False):
                deleted.append(eid)
                freed_bytes += dir_bytes

        if deleted:
            try:
                self.recalibrate_quality_scores()
            except Exception:
                pass

        return {
            "deleted_count": len(deleted),
            "deleted_ids": deleted,
            "freed_mb": round(float(freed_bytes) / (1024.0 * 1024.0), 2),
        }

    def prune_low_quality(self, min_duration_s: float = 2.5, min_peak_focus: float = 140.0) -> dict:
        """Delete non-starred clips that are too short or blurry to be watchable."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id FROM encounters
                WHERE COALESCE(starred, 0) = 0
                  AND (
                      duration_s < ?
                      OR peak_focus < ?
                      OR (avg_speed_um_s < 2.0 AND duration_s < 6.0 AND COALESCE(behavior_tags, '') NOT LIKE '%"macro_reveal"%')
                  )
                """,
                (float(min_duration_s), float(min_peak_focus)),
            ).fetchall()
            ids = [str(r["id"]) for r in rows]
        deleted: list[str] = []
        for eid in ids:
            if self.delete_encounter(eid):
                deleted.append(eid)
        return {"deleted_count": len(deleted), "deleted_ids": deleted}

    def list_encounters(self, limit: int = 100) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM encounters ORDER BY started_at DESC LIMIT ?",
                (max(1, min(500, int(limit))),),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_encounter(self, enc_id: str) -> Optional[dict]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM encounters WHERE id = ?", (enc_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def _resolve_source_video(self, enc: Mapping[str, Any]) -> Optional[Path]:
        if not enc or not enc.get("video_path"):
            return None
        vp = Path(str(enc["video_path"]))
        if vp.exists() and vp.stat().st_size > 128:
            return vp
        alt = vp.with_suffix(".webm")
        if alt.exists() and alt.stat().st_size > 128:
            return alt
        alt_mp4 = vp.with_suffix(".mp4")
        if alt_mp4.exists() and alt_mp4.stat().st_size > 128:
            return alt_mp4
        return None

    @staticmethod
    def _web_mp4_path_for(src_path: Path) -> Path:
        return src_path.with_name("clip_web.mp4")

    def _get_web_lock(self, enc_id: str) -> threading.Lock:
        with self._web_locks_guard:
            lk = self._web_locks.get(enc_id)
            if lk is None:
                lk = threading.Lock()
                self._web_locks[enc_id] = lk
            return lk

    def has_fresh_web_video(self, enc_id: str) -> bool:
        enc = self.get_encounter(enc_id)
        if not enc:
            return False
        src = self._resolve_source_video(enc)
        if src is None:
            return False
        web_mp4 = self._web_mp4_path_for(src)
        try:
            return web_mp4.exists() and web_mp4.stat().st_size > 1024 and web_mp4.stat().st_mtime >= src.stat().st_mtime - 1.0
        except OSError:
            return False

    def build_web_mp4(self, enc_id: str) -> Optional[Path]:
        """Transcode clip.webm/clip.mp4 -> faststart H.264 MP4 (~2.5-3.5 Mbps) cached beside original."""
        ffmpeg = _find_ffmpeg_exe()
        if not ffmpeg:
            return None
        enc = self.get_encounter(enc_id)
        if not enc:
            return None
        src = self._resolve_source_video(enc)
        if src is None:
            return None
        web_mp4 = self._web_mp4_path_for(src)
        lk = self._get_web_lock(enc_id)
        with lk:
            try:
                if (
                    web_mp4.exists()
                    and web_mp4.stat().st_size > 1024
                    and web_mp4.stat().st_mtime >= src.stat().st_mtime - 1.0
                ):
                    return web_mp4
            except OSError:
                pass
            tmp_mp4 = src.with_name(".clip_web.tmp.mp4")
            cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-c:v",
                "libx264",
                "-preset",
                "superfast",
                "-crf",
                "23",
                "-maxrate",
                "3500k",
                "-bufsize",
                "7000k",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-g",
                "40",
                "-movflags",
                "+faststart",
                "-threads",
                "2",
                "-an",
                str(tmp_mp4),
            ]
            try:
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=180,
                    creationflags=creationflags,
                )
                if proc.returncode == 0 and tmp_mp4.exists() and tmp_mp4.stat().st_size > 1024:
                    for _att in range(5):
                        try:
                            tmp_mp4.replace(web_mp4)
                            return web_mp4
                        except PermissionError:
                            time.sleep(0.15)
            except Exception:
                pass
            finally:
                if tmp_mp4.exists():
                    try:
                        tmp_mp4.unlink()
                    except OSError:
                        pass
            return None

    def _start_web_worker_locked(self) -> None:
        if self._web_worker_started:
            return
        self._web_worker_started = True

        def _worker() -> None:
            while True:
                enc_id = self._web_queue.get()
                try:
                    self.build_web_mp4(enc_id)
                except Exception:
                    pass
                finally:
                    with self._web_locks_guard:
                        self._web_queued.discard(enc_id)
                    self._web_queue.task_done()
                    # Gentle breather so live 20 FPS microscopy vision never loses CPU headroom
                    time.sleep(0.15)

        t = threading.Thread(target=_worker, name="autoscope-web-mp4", daemon=True)
        t.start()

    def enqueue_web_mp4(self, enc_id: str) -> bool:
        """Schedule non-blocking background H.264 +faststart transcode for smooth streaming."""
        if not enc_id or not _find_ffmpeg_exe():
            return False
        if self.has_fresh_web_video(enc_id):
            return False
        with self._web_locks_guard:
            if enc_id in self._web_queued:
                return False
            self._web_queued.add(enc_id)
            self._start_web_worker_locked()
        self._web_queue.put(enc_id)
        return True

    def prewarm_web_videos(self, limit: int = 500) -> int:
        """Enqueue missing web-optimized H.264 MP4s (highest quality & newest first)."""
        if not _find_ffmpeg_exe():
            return 0
        encs = self.list_encounters(limit=limit)
        # Prioritize top curated quality + newest clips so viewers hit warm cache first
        ordered = sorted(
            encs,
            key=lambda e: (
                1 if e.get("starred") else 0,
                float(e.get("quality_score") or 0.0),
                str(e.get("started_at") or ""),
            ),
            reverse=True,
        )
        queued = 0
        for e in ordered:
            eid = str(e.get("id") or "")
            if eid and self.enqueue_web_mp4(eid):
                queued += 1
        return queued

    def ensure_browser_video(self, enc_id: str, prefer_web_mp4: bool = True) -> Optional[tuple[Path, str]]:
        """Return a fast-streaming browser-playable (path, media_type) without blocking viewers.

        Prefers cached H.264 +faststart ``clip_web.mp4`` (~2.5-3.5 Mbps, 4-8x smaller than raw VP80 WebM
        and natively playable on iOS Safari/Chrome/Edge/Firefox). If not yet transcoded, schedules
        non-blocking background transcoding and immediately serves the existing browser-playable WebM.
        """
        enc = self.get_encounter(enc_id)
        if not enc or not enc.get("video_path"):
            return None
        vp = Path(enc["video_path"])
        src = self._resolve_source_video(enc)
        if src is None:
            return None

        if prefer_web_mp4:
            web_mp4 = self._web_mp4_path_for(src)
            try:
                if (
                    web_mp4.exists()
                    and web_mp4.stat().st_size > 1024
                    and web_mp4.stat().st_mtime >= src.stat().st_mtime - 1.0
                ):
                    return web_mp4, "video/mp4"
            except OSError:
                pass
            # Kick off low-priority background transcode; never stall this viewer's HTTP request
            self.enqueue_web_mp4(enc_id)

        if src.suffix.lower() == ".webm":
            return src, "video/webm"

        webm_path = vp.with_suffix(".webm")
        if webm_path.exists() and webm_path.stat().st_size > 128:
            return webm_path, "video/webm"

        # Transcode legacy mp4v MP4 -> Chrome/Edge-playable VP8 WebM (cached beside clip.mp4)
        with self._transcode_lock:
            if webm_path.exists() and webm_path.stat().st_size > 128:
                return webm_path, "video/webm"
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                return vp, "video/mp4"
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            if fps < 4.0 or fps > 60.0:
                fps = 20.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
            # Downscale slightly if > 960px wide for ultra-fast interactive browser scrubbing
            out_w, out_h = (960, int(round(h * 960 / w))) if w > 960 else (w, h)
            out_h = out_h - (out_h % 2)
            tmp_path = vp.with_name(f".{vp.stem}.tmp.webm")
            writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"VP80"), fps, (out_w, out_h))
            if not writer.isOpened():
                cap.release()
                return vp, "video/mp4"
            n_written = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    writer.write(frame)
                    n_written += 1
            finally:
                cap.release()
                writer.release()

            if n_written > 0 and tmp_path.exists() and tmp_path.stat().st_size > 128:
                tmp_path.replace(webm_path)
                return webm_path, "video/webm"
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
            return vp, "video/mp4"

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["starred"] = bool(d.get("starred", 0))
        d["stabilized"] = bool(d.get("stabilized", 0))
        d["smoothness_score"] = round(float(d.get("smoothness_score") if d.get("smoothness_score") is not None else 100.0), 1)
        rc = d.get("raw_craft_score")
        d["raw_craft_score"] = round(float(rc if rc is not None else (d.get("quality_score") or 0.0)), 1)
        d["uniqueness_score"] = round(float(d.get("uniqueness_score") if d.get("uniqueness_score") is not None else 50.0), 1)
        d["sharp_frames"] = int(d.get("sharp_frames") or 0)
        d["active_frames"] = int(d.get("active_frames") or 0)
        d["max_sharp_microbes"] = int(d.get("max_sharp_microbes") or 1)
        d["multi_frames"] = int(d.get("multi_frames") or 0)
        d["interaction_events"] = int(d.get("interaction_events") or 0)
        try:
            d["behavior_tags"] = json.loads(d.get("behavior_tags") or "[]")
        except Exception:
            d["behavior_tags"] = []
        return d


class EncounterRecorder:
    """Records browser-native WebM/MP4 encounter clips with pre-roll, telemetry, sharpest crops, and quality gating."""

    def __init__(self, catalog: EncounterCatalog) -> None:
        self.catalog = catalog
        self._lock = threading.RLock()
        self._active_id: Optional[str] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._telemetry_fp = None
        self._started_mono: float = 0.0
        self._frame_count: int = 0
        self._live_frames: int = 0
        self._sharp_frames: int = 0
        self._active_frames: int = 0
        self._peak_focus: float = 0.0
        self._peak_speed: float = 0.0
        self._speed_sum: float = 0.0
        self._diam_sum: float = 0.0
        self._peak_diam_um: float = 0.0
        self._valid_frames: int = 0
        self._focus_samples: list[float] = []
        self._max_net_disp_um: float = 0.0
        self._max_travel_um: float = 0.0
        self._max_sharp_microbes: int = 0
        self._multi_frames: int = 0
        self._interaction_events: int = 0
        self._close_encounter_frames: int = 0
        self._turn_events: int = 0
        self._in_close_encounter: bool = False
        self._stage_travel_deg: float = 0.0
        self._prev_stage_xy: Optional[tuple[float, float]] = None
        self._centered_frames: int = 0
        self._static_bg_frames: int = 0
        self._dramatic_frames: int = 0
        self._habitat_camp_frames: int = 0
        self._peak_scene_change_pct: float = 0.0
        self._shift_samples: list[tuple[float, float]] = []
        self._video_path: Optional[Path] = None
        self._raw_capture_path: Optional[Path] = None
        self._cinema_tripod_1080p: bool = False
        self._capture_mode: str = "standard"
        self._allow_intentional_pan: bool = False
        self._reveal_tags: list[str] = []
        self._best_reveal_bgr: Optional[np.ndarray] = None
        self._best_reveal_focus: float = -1.0
        self._enc_size: tuple[int, int] = (0, 0)
        self._objective: str = "10x"
        self._best_frame_path: Optional[Path] = None
        self._best_crop_path: Optional[Path] = None
        self._enc_dir: Optional[Path] = None
        self._size: tuple[int, int] = (0, 0)
        self._sharp_frame_thresh: float = 950.0
        self._write_q: Optional[queue.Queue] = None
        self._write_thread: Optional[threading.Thread] = None
        self._finalizer_threads: list[threading.Thread] = []
        self._enhance_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
        self._enhance_still_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
        self._preroll_s: float = 0.0
        self._max_encode_fps: Optional[float] = None
        self._target_fps: float = 20.0
        self._last_video_write_mono: float = 0.0
        self._next_video_write_mono: float = 0.0
        self._is_rare_specimen: bool = False
        self._rare_reason: str = ""
        self._max_duration_s: float = STANDARD_MAX_RECORD_DURATION_S
        self._idle_grace_s: float = STANDARD_IDLE_GRACE_S
        self._rare_followed_xy: bool = False
        self._pulsating_frames: int = 0
        self._giant_flyby_frames: int = 0

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._active_id is not None

    @property
    def active_duration_s(self) -> float:
        with self._lock:
            if self._active_id is None:
                return 0.0
            return max(0.0, time.monotonic() - self._started_mono)

    @property
    def active_encounter_id(self) -> Optional[str]:
        with self._lock:
            return self._active_id

    @property
    def is_rare_recording(self) -> bool:
        with self._lock:
            return bool(self._active_id is not None and self._is_rare_specimen)

    @property
    def rare_reason(self) -> str:
        with self._lock:
            return self._rare_reason if self._active_id is not None else ""

    @property
    def max_duration_s(self) -> float:
        with self._lock:
            return float(self._max_duration_s)

    @property
    def idle_grace_s(self) -> float:
        with self._lock:
            return float(self._idle_grace_s)

    def promote_to_rare(
        self,
        reason: str = "",
        max_duration_s: float = RARE_MAX_RECORD_DURATION_S,
        extra_idle_grace_s: float = RARE_EXTRA_IDLE_GRACE_S,
    ) -> bool:
        """Upgrade an active recording to rare-specimen budget (extended max duration & idle grace)."""
        with self._lock:
            if self._active_id is None:
                return False
            was_rare = self._is_rare_specimen
            self._is_rare_specimen = True
            if reason and not self._rare_reason:
                self._rare_reason = str(reason)
            self._max_duration_s = max(float(self._max_duration_s), float(max_duration_s))
            if not was_rare:
                self._idle_grace_s = float(self._idle_grace_s) + max(0.0, float(extra_idle_grace_s))
            return not was_rare

    def mark_rare_followed(self) -> None:
        """Record that active XY stage tracking followed a rare specimen during this clip."""
        with self._lock:
            if self._active_id is not None:
                self._rare_followed_xy = True

    def start(
        self,
        frame_shape: tuple[int, int],
        fps: float,
        objective: str,
        track_id: int,
        preroll_jpegs: Optional[list[tuple[float, bytes]]] = None,
        sharp_frame_thresh: float = 950.0,
        enhance_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        preroll_frames: Optional[list[tuple[float, np.ndarray]]] = None,
        enhance_still_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        max_encode_fps: Optional[float] = None,
        cinema_tripod_1080p: bool = False,
        capture_mode: str = "standard",
        allow_intentional_pan: bool = False,
        reveal_tags: Optional[list[str]] = None,
        is_rare: bool = False,
        rare_reason: str = "",
        max_duration_s: Optional[float] = None,
        idle_grace_s: Optional[float] = None,
    ) -> str:
        with self._lock:
            if self._active_id is not None:
                self.stop(discard_if_poor=True)

            norm_mode = str(capture_mode or "standard").strip().lower()
            if norm_mode not in ("standard", "macro_reveal"):
                norm_mode = "standard"
            is_macro_reveal = (norm_mode == "macro_reveal") or bool(allow_intentional_pan)
            if is_macro_reveal:
                norm_mode = "macro_reveal"

            h, w = frame_shape
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            enc_id = f"enc_{stamp}_t{track_id}"
            enc_dir = self.catalog.encounters_dir / enc_id
            if enc_dir.exists():
                enc_id = f"enc_{stamp}_{int((time.time() % 1.0) * 1000):03d}_t{track_id}"
                enc_dir = self.catalog.encounters_dir / enc_id
            enc_dir.mkdir(parents=True, exist_ok=True)

            best_frame_path = enc_dir / "best_frame.jpg"
            best_crop_path = enc_dir / "best_crop.jpg"
            telemetry_path = enc_dir / "telemetry.jsonl"

            target_fps = max(5.0, min(60.0, float(fps) if fps and fps > 1.0 else 20.0))
            if max_encode_fps is not None and max_encode_fps > 1.0:
                target_fps = min(target_fps, float(max_encode_fps))
            video_path = enc_dir / "clip.webm"
            raw_capture_path: Optional[Path] = None
            use_cinema_raw = bool((not is_macro_reveal) and cinema_tripod_1080p and w >= 1600)
            if use_cinema_raw:
                # Full native 1920x1080 MJPG intermediate (~82 FPS = 4x real-time, 0 dropped frames) ->
                # post-capture Cinema Auto-Director trims dead air & reframes into crisp 1280x720 VP80 WebM!
                enc_w, enc_h = (w & ~1), (h & ~1)
                raw_capture_path = enc_dir / "raw_1080p.avi"
                writer = cv2.VideoWriter(str(raw_capture_path), cv2.VideoWriter_fourcc(*"MJPG"), target_fps, (enc_w, enc_h))
                if not writer.isOpened():
                    use_cinema_raw = False
                    raw_capture_path = None
            if not use_cinema_raw:
                if is_macro_reveal or is_rare:
                    # Direct native-resolution (e.g. 1920x1080 @ 20 FPS) VP80 WebM for Macro Reveals & Rare Specimen Follows!
                    enc_w, enc_h = (w & ~1), (h & ~1)
                else:
                    # Encode browser-native WebM at crisp HD 1280x720 (benchmarked ~57 FPS CPU VP80 on darkfield =
                    # 2.8x faster than real-time 20 FPS CFR, exact 1:1 native 1080p sensor crop at 1.5x zoom!)
                    # while keeping best_frame.jpg & best_crop.jpg at full native 1920x1080 sensor resolution!
                    enc_w, enc_h = (1280, int(round(h * 1280 / w)) & ~1) if w > 1280 else (w, h)
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"VP80"), target_fps, (enc_w, enc_h))
                if not writer.isOpened():
                    video_path = enc_dir / "clip.mp4"
                    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), target_fps, (enc_w, enc_h))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open VideoWriter at {video_path}")

            # Asynchronous background writer thread: encodes VP8 WebM off the real-time vision thread so
            # recording start NEVER stalls tracking on fast 100+ um/s swimmers!
            write_q: queue.Queue = queue.Queue(maxsize=640 if (is_macro_reveal or is_rare) else 400)
            written = 0
            min_pre_dt = (0.90 / target_fps) if (max_encode_fps is not None and max_encode_fps > 1.0) else 0.0
            last_pre_ts = -1e9
            if preroll_frames:
                for p_ts, pre_img in preroll_frames:
                    if min_pre_dt > 0.0 and (p_ts - last_pre_ts) < min_pre_dt:
                        continue
                    last_pre_ts = p_ts
                    try:
                        write_q.put_nowait(("bgr", pre_img))
                        written += 1
                    except queue.Full:
                        break
            elif preroll_jpegs:
                for p_ts, jpg_bytes in preroll_jpegs:
                    if min_pre_dt > 0.0 and (p_ts - last_pre_ts) < min_pre_dt:
                        continue
                    last_pre_ts = p_ts
                    try:
                        write_q.put_nowait(("jpeg", jpg_bytes))
                        written += 1
                    except queue.Full:
                        break

            def _writer_loop(
                vw: cv2.VideoWriter,
                q: queue.Queue,
                size: tuple[int, int],
                efn: Optional[Callable[[np.ndarray], np.ndarray]],
            ) -> None:
                tw, th = size
                try:
                    while True:
                        item = q.get()
                        if item is None:
                            break
                        kind, payload = item
                        if kind == "jpeg":
                            arr = np.frombuffer(payload, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if img is None:
                                continue
                            if img.shape[1] != tw or img.shape[0] != th:
                                img = cv2.resize(img, (tw, th))
                            if efn is not None:
                                try:
                                    img = efn(img)
                                except Exception:
                                    pass
                            vw.write(img)
                        elif kind == "bgr":
                            img = payload
                            if efn is not None:
                                try:
                                    img = efn(img)
                                except Exception:
                                    pass
                            if img.shape[1] != tw or img.shape[0] != th:
                                img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
                            vw.write(img)
                finally:
                    try:
                        vw.release()
                    except Exception:
                        pass

            wt = threading.Thread(
                target=_writer_loop,
                args=(writer, write_q, (enc_w, enc_h), enhance_fn),
                name=f"autoscope-rec-{track_id}",
                daemon=True,
            )
            wt.start()

            self._active_id = enc_id
            self._writer = writer
            self._write_q = write_q
            self._write_thread = wt
            self._enhance_fn = enhance_fn
            self._enhance_still_fn = enhance_still_fn if enhance_still_fn is not None else enhance_fn
            self._telemetry_fp = telemetry_path.open("w", encoding="utf-8")
            self._started_mono = time.monotonic()
            self._target_fps = target_fps
            self._max_encode_fps = float(max_encode_fps) if (max_encode_fps is not None and max_encode_fps > 1.0) else None
            self._last_video_write_mono = 0.0
            self._next_video_write_mono = self._started_mono
            self._preroll_s = written / max(5.0, target_fps)
            self._frame_count = written
            self._live_frames = 0
            self._sharp_frames = 0
            self._active_frames = 0
            self._peak_focus = 0.0
            self._peak_speed = 0.0
            self._speed_sum = 0.0
            self._diam_sum = 0.0
            self._peak_diam_um = 0.0
            self._valid_frames = 0
            self._focus_samples = []
            self._max_net_disp_um = 0.0
            self._max_travel_um = 0.0
            self._max_sharp_microbes = 0
            self._multi_frames = 0
            self._interaction_events = 0
            self._close_encounter_frames = 0
            self._turn_events = 0
            self._in_close_encounter = False
            self._stage_travel_deg = 0.0
            self._prev_stage_xy = None
            self._centered_frames = 0
            self._static_bg_frames = 0
            self._dramatic_frames = 0
            self._habitat_camp_frames = 0
            self._peak_scene_change_pct = 0.0
            self._shift_samples = []
            self._video_path = video_path
            self._raw_capture_path = raw_capture_path
            self._cinema_tripod_1080p = use_cinema_raw
            self._capture_mode = norm_mode
            self._allow_intentional_pan = bool(is_macro_reveal)
            self._reveal_tags = [str(t).strip() for t in (reveal_tags or []) if str(t).strip()]
            self._best_reveal_bgr = None
            self._best_reveal_focus = -1.0
            self._enc_size = (enc_w, enc_h)
            self._objective = str(objective or "10x").strip().lower()
            self._best_frame_path = best_frame_path
            self._best_crop_path = best_crop_path
            self._enc_dir = enc_dir
            self._size = (w, h)
            self._sharp_frame_thresh = max(120.0, float(sharp_frame_thresh))
            self._is_rare_specimen = bool(is_rare)
            self._rare_reason = str(rare_reason or "")
            if max_duration_s is not None:
                self._max_duration_s = float(max_duration_s)
            else:
                self._max_duration_s = RARE_MAX_RECORD_DURATION_S if is_rare else STANDARD_MAX_RECORD_DURATION_S
            if idle_grace_s is not None:
                self._idle_grace_s = float(idle_grace_s)
            else:
                self._idle_grace_s = (
                    (STANDARD_IDLE_GRACE_S + RARE_EXTRA_IDLE_GRACE_S)
                    if is_rare
                    else STANDARD_IDLE_GRACE_S
                )
            self._rare_followed_xy = False
            self._pulsating_frames = 0
            self._giant_flyby_frames = 0

            self.catalog.create_encounter(
                enc_id=enc_id,
                started_at=datetime.now().isoformat(timespec="seconds"),
                objective=objective,
                track_id=track_id,
                video_path=str(video_path),
                best_frame_path=str(best_frame_path),
                best_crop_path=str(best_crop_path),
                telemetry_path=str(telemetry_path),
            )
            return enc_id

    def write_frame(
        self,
        bgr: np.ndarray,
        track_dict: Optional[dict],
        stage_pos: dict,
        scene_dict: Optional[dict] = None,
    ) -> None:
        with self._lock:
            if self._active_id is None or self._write_q is None:
                return
            w, h = self._size
            now_w = time.monotonic()
            if self._max_encode_fps is None:
                try:
                    self._write_q.put_nowait(("bgr", bgr.copy()))
                    self._frame_count += 1
                except queue.Full:
                    pass
            else:
                # Drift-free CFR phase accumulator: guarantees exact 1.00x real-time playback (+/- 2%)!
                step_s = 1.0 / max(5.0, self._target_fps)
                if now_w >= self._next_video_write_mono:
                    if (now_w - self._next_video_write_mono) > (step_s * 3.0):
                        self._next_video_write_mono = now_w - step_s
                    emits = 0
                    frame_cp = bgr.copy()
                    while now_w >= self._next_video_write_mono and emits < 2:
                        self._next_video_write_mono += step_s
                        self._last_video_write_mono = now_w
                        emits += 1
                        try:
                            self._write_q.put_nowait(("bgr", frame_cp))
                            self._frame_count += 1
                        except queue.Full:
                            break
            self._live_frames += 1

            if self._capture_mode == "macro_reveal":
                focus = float(track_dict.get("focus_score", 0.0)) if track_dict else 0.0
                if focus <= 0.0:
                    focus = compute_macro_reveal_focus(bgr)
                self._valid_frames += 1
                self._focus_samples.append(focus)
                if focus >= self._sharp_frame_thresh:
                    self._sharp_frames += 1
                if focus > self._peak_focus:
                    self._peak_focus = focus
                sx_p = stage_pos.get("X") if isinstance(stage_pos, dict) else None
                sy_p = stage_pos.get("Y") if isinstance(stage_pos, dict) else None
                if sx_p is not None and sy_p is not None:
                    cur_sxy = (float(sx_p), float(sy_p))
                    if self._prev_stage_xy is not None:
                        step_d = ((cur_sxy[0] - self._prev_stage_xy[0]) ** 2 + (cur_sxy[1] - self._prev_stage_xy[1]) ** 2) ** 0.5
                        if 0.01 <= step_d <= 25.0:
                            self._stage_travel_deg += step_d
                    self._prev_stage_xy = cur_sxy
                if self._best_reveal_bgr is None or focus > self._best_reveal_focus:
                    self._best_reveal_focus = focus
                    self._best_reveal_bgr = bgr if (bgr.shape[1] == w and bgr.shape[0] == h) else cv2.resize(bgr, (w, h))
                    self._best_reveal_bgr = self._best_reveal_bgr.copy()
                # Write an immediate placeholder thumbnail on the first frame so live UI previews never 404
                if self._best_frame_path and not self._best_frame_path.exists():
                    save_macro_reveal_stills(
                        self._best_reveal_bgr,
                        self._best_frame_path,
                        self._best_crop_path,
                        still_fn=self._enhance_still_fn,
                    )
                if self._telemetry_fp is not None:
                    rec = {
                        "t_s": round(time.monotonic() - self._started_mono, 3),
                        "stage": stage_pos,
                        "focus_score": round(focus, 1),
                        "capture_mode": "macro_reveal",
                        "target": track_dict,
                    }
                    self._telemetry_fp.write(json.dumps(rec) + "\n")
                return

            focus = float(track_dict.get("focus_score", 0.0)) if track_dict else 0.0
            speed = float(track_dict.get("speed_um_s", 0.0)) if track_dict else 0.0
            diam = float(track_dict.get("equiv_diam_um", 0.0)) if track_dict else 0.0
            net_disp = float(track_dict.get("net_disp_um", 0.0)) if track_dict else 0.0
            tot_travel = float(track_dict.get("total_travel_um", 0.0)) if track_dict else 0.0
            misses = int(track_dict.get("misses", 0)) if track_dict else 99
            suppressed = bool(track_dict.get("suppressed", False)) if track_dict else False
            border_clipped = bool(track_dict.get("border_clipped", False)) if track_dict else False
            is_static_bg = bool(track_dict.get("is_static_bg", False)) if track_dict else False
            if is_static_bg:
                self._static_bg_frames += 1
            if track_dict and "stage_shift_px" in track_dict:
                sh = track_dict["stage_shift_px"]
                if isinstance(sh, (list, tuple)) and len(sh) >= 2:
                    self._shift_samples.append((float(sh[0]), float(sh[1])))

            # NEVER credit frozen/suppressed, static-background-hijacked, border-clipped, or missed-target frames!
            is_valid_frame = (
                (track_dict is not None)
                and (not suppressed)
                and (not border_clipped)
                and (not is_static_bg)
                and (misses == 0)
            )
            if is_valid_frame:
                self._valid_frames += 1
                self._speed_sum += speed
                self._diam_sum += diam
                if diam > self._peak_diam_um:
                    self._peak_diam_um = diam
                self._focus_samples.append(focus)
                if net_disp > self._max_net_disp_um:
                    self._max_net_disp_um = net_disp
                if tot_travel > self._max_travel_um:
                    self._max_travel_um = tot_travel
                # Track real XY stage pursuit distance & centered framing for documentary chase scoring!
                sx_p = stage_pos.get("X") if isinstance(stage_pos, dict) else None
                sy_p = stage_pos.get("Y") if isinstance(stage_pos, dict) else None
                if sx_p is not None and sy_p is not None:
                    cur_sxy = (float(sx_p), float(sy_p))
                    if self._prev_stage_xy is not None:
                        step_d = ((cur_sxy[0] - self._prev_stage_xy[0]) ** 2 + (cur_sxy[1] - self._prev_stage_xy[1]) ** 2) ** 0.5
                        if 0.04 <= step_d <= 8.0:
                            self._stage_travel_deg += step_d
                    self._prev_stage_xy = cur_sxy
                err_px_f = track_dict.get("err_px") if track_dict else None
                fw_f = float(track_dict.get("frame_w") or w or 1280.0) if track_dict else float(w or 1280.0)
                if err_px_f is not None and float(err_px_f) <= (0.35 * 0.5 * fw_f):
                    self._centered_frames += 1
                # Objective-calibrated foreground-masked sharpness gate:
                if focus >= self._sharp_frame_thresh:
                    self._sharp_frames += 1
                if speed >= 3.8:
                    self._active_frames += 1
                if speed > self._peak_speed:
                    self._peak_speed = speed
                area_puls_f = float(track_dict.get("area_pulsation_ratio", 0.0) or 0.0) if track_dict else 0.0
                ext_puls_f = float(track_dict.get("extent_pulsation_ratio", 0.0) or 0.0) if track_dict else 0.0
                if area_puls_f >= 0.22 or ext_puls_f >= 0.18:
                    self._pulsating_frames += 1
                if track_dict is not None and is_sharp_giant_flyby(track_dict, objective=self._objective):
                    self._giant_flyby_frames += 1
                    if not self._is_rare_specimen:
                        self.promote_to_rare(reason="sharp_giant_flyby")
                if (not self._is_rare_specimen) and track_dict is not None:
                    tr_rare, tr_rare_reason = is_rare_specimen(track_dict, objective=self._objective)
                    if tr_rare:
                        self.promote_to_rare(reason=tr_rare_reason)

                # Multi-microbe, habitat camp & dramatic large-organism arrival tracking (documentary gold!)
                if scene_dict and not suppressed:
                    n_sharp = int(scene_dict.get("sharp_microbe_count", 1 if focus >= self._sharp_frame_thresh else 0))
                    if n_sharp > self._max_sharp_microbes:
                        self._max_sharp_microbes = n_sharp
                    if n_sharp >= 2:
                        self._multi_frames += 1
                    is_close = bool(scene_dict.get("close_encounter", False))
                    if is_close:
                        self._close_encounter_frames += 1
                        if not self._in_close_encounter:
                            self._interaction_events += 1
                            self._in_close_encounter = True
                    else:
                        self._in_close_encounter = False
                    if bool(scene_dict.get("turning_event", False)):
                        self._turn_events += 1
                        if n_sharp >= 2:
                            self._interaction_events += 1
                    if bool(scene_dict.get("dramatic_arrival", False)):
                        self._dramatic_frames += 1
                        sc_pct = float(scene_dict.get("scene_change_pct", 0.0) or 0.0)
                        if sc_pct > self._peak_scene_change_pct:
                            self._peak_scene_change_pct = sc_pct
                    if bool(scene_dict.get("habitat_camp", False)):
                        self._habitat_camp_frames += 1
                elif focus >= self._sharp_frame_thresh and self._max_sharp_microbes < 1:
                    self._max_sharp_microbes = 1

            # Save sharpest VALID, non-static, well-centered frame & padded organism crop
            err_for_crop = float(track_dict.get("err_px", 0.0) or 0.0) if track_dict else 0.0
            fw_for_crop = float(track_dict.get("frame_w") or w or 1280.0) if track_dict else float(w or 1280.0)
            crop_centered_ok = (err_for_crop <= 0.42 * fw_for_crop)
            if (is_valid_frame and crop_centered_ok and focus >= self._peak_focus) or (self._best_frame_path and not self._best_frame_path.exists()):
                if is_valid_frame:
                    self._peak_focus = max(self._peak_focus, focus)
                save_img = bgr if (bgr.shape[1] == w and bgr.shape[0] == h) else cv2.resize(bgr, (w, h))
                still_fn = self._enhance_still_fn
                if still_fn is not None:
                    try:
                        enh_img = still_fn(save_img)
                        if enh_img is not None and enh_img.shape[:2] == (h, w):
                            save_img = enh_img
                    except Exception:
                        pass
                if self._best_frame_path:
                    cv2.imwrite(str(self._best_frame_path), save_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if self._best_crop_path and track_dict and "bbox" in track_dict:
                    x, y, bw, bh = track_dict["bbox"]
                    # Reject anomalous merged-clump wide bboxes (>35% normal, >55% dramatic macro) so best_crop stays a tight portrait
                    max_crop_f = 0.55 if (scene_dict and scene_dict.get("dramatic_arrival")) else 0.35
                    if (bw <= w * max_crop_f and bh <= h * max_crop_f) or not self._best_crop_path.exists():
                        pad = max(32, int(max(bw, bh) * 0.65))
                        x0 = max(0, int(x) - pad)
                        y0 = max(0, int(y) - pad)
                        x1 = min(w, int(x + bw) + pad)
                        y1 = min(h, int(y + bh) + pad)
                        crop = save_img[y0:y1, x0:x1]
                        if crop.size > 0:
                            cv2.imwrite(str(self._best_crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            if self._telemetry_fp is not None:
                rec = {
                    "t_s": round(time.monotonic() - self._started_mono, 3),
                    "stage": stage_pos,
                    "target": track_dict,
                }
                self._telemetry_fp.write(json.dumps(rec) + "\n")

    def _append_clip_audit(self, entry: dict) -> None:
        """Append a compact saved/discarded outcome record to data/clip_audit_log.jsonl (capped at 400 lines)."""
        try:
            audit_path = Path(self.catalog.encounters_dir).parent / "clip_audit_log.jsonl"
            rec = {"ts": datetime.now().isoformat(timespec="seconds"), **entry}
            line = json.dumps(rec, separators=(",", ":"))
            with self._lock:
                lines: list[str] = []
                if audit_path.exists():
                    lines = audit_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                lines.append(line)
                if len(lines) > 400:
                    lines = lines[-400:]
                audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass

    def read_clip_audit(self, limit: int = 40) -> list[dict]:
        """Return most-recent saved/discarded clip audit records (newest first)."""
        try:
            audit_path = Path(self.catalog.encounters_dir).parent / "clip_audit_log.jsonl"
            if not audit_path.exists():
                return []
            raw_lines = [l for l in audit_path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            out: list[dict] = []
            for l in reversed(raw_lines[-max(1, min(400, int(limit))):]):
                try:
                    out.append(json.loads(l))
                except Exception:
                    continue
            return out
        except Exception:
            return []

    def wait_pending_finalizers(self, timeout_s: float = 30.0) -> None:
        """Wait for any background WebM encoding finalizers to flush cleanly."""
        with self._lock:
            threads = [t for t in self._finalizer_threads if t.is_alive()]
        deadline = time.monotonic() + max(0.5, float(timeout_s))
        for t in threads:
            rem = max(0.1, deadline - time.monotonic())
            t.join(timeout=rem)
        with self._lock:
            self._finalizer_threads = [t for t in self._finalizer_threads if t.is_alive()]

    def stop(
        self,
        discard_if_poor: bool = False,
        min_duration_s: float = 2.6,
        min_peak_focus: float = 1350.0,
        min_med_focus: Optional[float] = None,
        async_finalize: bool = False,
        on_complete: Optional[Callable[[dict], None]] = None,
        auto_stabilize: bool = False,
        on_discard: Optional[Callable[[dict], None]] = None,
    ) -> Optional[dict]:
        with self._lock:
            if self._active_id is None:
                return None
            enc_id = self._active_id
            video_path_local = self._video_path
            raw_capture_local = self._raw_capture_path
            cinema_tripod_local = bool(self._cinema_tripod_1080p)
            macro_reveal_local = bool(self._capture_mode == "macro_reveal" or self._allow_intentional_pan)
            reveal_tags_local = list(self._reveal_tags)
            is_rare_local = bool(self._is_rare_specimen)
            rare_followed_local = bool(self._rare_followed_xy)
            pulsating_frames_local = int(self._pulsating_frames)
            best_reveal_bgr_local = self._best_reveal_bgr
            still_fn_local = self._enhance_still_fn
            enc_size_local = self._enc_size
            obj_local = str(getattr(self, "_objective", "10x") or "10x").strip().lower()
            best_frame_local = self._best_frame_path
            best_crop_local = self._best_crop_path
            eff_med_min = float(min_med_focus) if min_med_focus is not None else min(900.0, min_peak_focus * 0.67)
            sharp_ceil = max(1400.0, min_peak_focus * 1.92)
            live_dur_s = max(0.0, time.monotonic() - self._started_mono)
            duration_s = live_dur_s + self._preroll_s
            frames = self._frame_count
            live_n = max(1, self._live_frames)
            valid_n = max(1, self._valid_frames)
            avg_speed = self._speed_sum / valid_n
            avg_diam = self._diam_sum / valid_n
            med_focus = float(np.median(self._focus_samples)) if self._focus_samples else 0.0
            valid_ratio = self._valid_frames / live_n
            sharp_ratio = self._sharp_frames / live_n
            sharp_ratio_valid = self._sharp_frames / valid_n
            active_ratio = self._active_frames / live_n
            active_ratio_valid = self._active_frames / valid_n
            peak_focus_val = max(
                float(self._peak_focus),
                float(max(self._focus_samples)) if self._focus_samples else 0.0,
            )
            sharp_frames_val = int(self._sharp_frames)
            active_frames_val = int(self._active_frames)
            max_net_disp_val = float(self._max_net_disp_um)
            max_sharp_val = max(1, int(self._max_sharp_microbes))
            multi_frames_val = int(self._multi_frames)
            interact_val = int(self._interaction_events)
            stage_travel_local = float(self._stage_travel_deg)
            frame_w_val = int(self._size[0] or 1280)

            # Live optical smoothness score from recorded inter-frame shift telemetry (0..100)
            from app.vision.stabilizer import (
                cinema_polish_tripod_clip,
                compute_smoothness_metrics,
                grade_clip_video_quality,
                stabilize_video_file,
            )
            if len(self._shift_samples) >= 4:
                sh_dx = np.array([p[0] for p in self._shift_samples], dtype=np.float64)
                sh_dy = np.array([p[1] for p in self._shift_samples], dtype=np.float64)
                live_smoothness = float(compute_smoothness_metrics(sh_dx, sh_dy, frame_w_val)["smoothness_score"])
            else:
                live_smoothness = 100.0

            # Honest documentary-readiness quality score (0..100):
            # Rewards razor-sharp focus, vigorous motility, multi-FOV active high-speed stage pursuit,
            # sustained duration, 2+ simultaneous sharp organisms interacting, AND cinema smoothness!
            sharp_pts = min(36.0, (min(med_focus, sharp_ceil) / sharp_ceil) * 18.0 + sharp_ratio_valid * 18.0)
            motil_pts = min(24.0, (min(avg_speed, 45.0) / 45.0) * 12.0 + active_ratio_valid * 12.0)
            dur_pts = min(14.0, (min(duration_s, 18.0) / 18.0) * 14.0)
            centered_ratio = self._centered_frames / max(1, valid_n)
            chase_pts = min(
                10.0,
                (min(self._stage_travel_deg, 4.5) / 4.5) * 7.0
                + (3.0 * centered_ratio if self._stage_travel_deg >= 1.0 else 0.0),
            )
            multi_ratio = self._multi_frames / max(1, live_n)
            multi_pts = min(
                14.0,
                (6.0 if self._max_sharp_microbes >= 2 else 0.0)
                + (4.0 if self._max_sharp_microbes >= 3 else 0.0)
                + multi_ratio * 8.0,
            )
            interact_pts = min(12.0, self._interaction_events * 3.5 + (4.0 if self._close_encounter_frames >= 8 else 0.0))
            dramatic_pts = min(14.0, self._dramatic_frames * 0.65 + self._peak_scene_change_pct * 1.4)
            habitat_pts = 6.0 if (self._habitat_camp_frames >= 14 and self._stage_travel_deg < 0.35) else 0.0
            base_quality = min(
                100.0,
                (sharp_pts + motil_pts + dur_pts + chase_pts + multi_pts + interact_pts + dramatic_pts + habitat_pts)
                * min(1.0, valid_ratio / 0.55),
            )
            is_hm_obj = obj_local in ("40x", "100x")
            giant_diam_req = 14.0 if is_hm_obj else 40.0
            giant_peak_f_req = max(min_peak_focus * 1.10, 1350.0 if is_hm_obj else 2400.0)
            giant_med_f_req = max(eff_med_min, 950.0 if is_hm_obj else 1450.0)
            giant_disp_req = 10.0 if is_hm_obj else 20.0
            giant_spd_req = 12.0 if is_hm_obj else 20.0
            has_sharp_giant_flyby = bool(
                (not macro_reveal_local)
                and (
                    self._giant_flyby_frames >= 3
                    or (self._peak_diam_um >= giant_diam_req and max_net_disp_val >= giant_disp_req and self._sharp_frames >= 4)
                )
                and duration_s >= 0.45
                and self._valid_frames >= 4
                and self._sharp_frames >= 3
                and peak_focus_val >= giant_peak_f_req
                and med_focus >= giant_med_f_req
                and (max_net_disp_val >= giant_disp_req or avg_speed >= giant_spd_req)
                and (self._static_bg_frames / live_n) < 0.35
            )
            dramatic_frames_val = int(self._dramatic_frames)
            peak_sc_pct_val = float(self._peak_scene_change_pct)

            def _apply_smoothness_grade(sm_val: float) -> float:
                sf = 0.55 + 0.45 * (max(0.0, min(100.0, float(sm_val))) / 100.0)
                q = min(100.0, base_quality * sf)
                if peak_focus_val < min_peak_focus or med_focus < eff_med_min or sharp_ratio_valid < 0.45:
                    if not (dramatic_frames_val >= 8 and peak_sc_pct_val >= 1.8 and peak_focus_val >= min_peak_focus * 0.55):
                        q = min(q, 28.0)
                if active_frames_val < 10 and max_net_disp_val < 22.0 and dramatic_frames_val < 6 and (not has_sharp_giant_flyby):
                    q = min(q, 22.0)
                return q

            quality = _apply_smoothness_grade(live_smoothness)

            discard_reason: Optional[str] = None
            if discard_if_poor:
                if macro_reveal_local:
                    # Intentional Macro Reveal pan / Z-glide: bypass tripod drift, too_static, and tiny_phantom gates!
                    if frames < 2:
                        discard_reason = f"empty macro reveal ({frames}f)"
                else:
                    if cinema_tripod_local:
                        # Studio Tripod 1080p Cinema Auto-Director evaluates ALL pre-roll + live native 1080p pixels
                        # directly via p15 foreground segmentation & auto-trimming — do NOT pre-discard razor-sharp
                        # high-displacement swimmers (e.g. F=13,980, disp=240um) just because half their transit
                        # occurred inside the 2.2s pre-roll before trigger!
                        too_short = (
                            (duration_s < 0.45 or self._valid_frames < 4)
                            if has_sharp_giant_flyby
                            else (duration_s < min_duration_s or self._valid_frames < 4)
                        )
                        too_empty = False
                        too_blurry = (
                            (peak_focus_val < giant_peak_f_req or med_focus < giant_med_f_req or self._sharp_frames < 3)
                            if has_sharp_giant_flyby
                            else (peak_focus_val < min_peak_focus and self._dramatic_frames < 4)
                        )
                        if has_sharp_giant_flyby:
                            tiny_phantom = False
                        elif is_hm_obj:
                            tiny_phantom = avg_diam < 5.0 and self._peak_diam_um < 6.5
                        elif peak_focus_val >= 12000.0:
                            tiny_phantom = avg_diam < 11.8 and self._peak_diam_um < 14.5
                        else:
                            tiny_phantom = avg_diam < 14.5 and self._peak_diam_um < 17.5
                        has_pulsating_rare = (
                            is_rare_local
                            and pulsating_frames_local >= 6
                            and peak_focus_val >= (min_peak_focus * 0.70)
                        )
                        # Scale net-displacement floor to active magnification (at 40x, 10.5 um = ~62 px across a 325 um FOV;
                        # previously hardcoded 24 um = 141 px killed 10-28s real 40x grazing/swimming clips before cinema polish!)
                        tripod_disp_floor = 10.5 if is_hm_obj else 24.0
                        tripod_disp_cap = 36.0 if is_hm_obj else 65.0
                        too_static = (
                            False
                            if has_sharp_giant_flyby
                            else (
                                self._max_net_disp_um < max(tripod_disp_floor, min(tripod_disp_cap, avg_diam * 1.10))
                                and self._stage_travel_deg < 1.2
                                and self._dramatic_frames < 2
                                and (not has_pulsating_rare)
                            )
                        )
                    else:
                        too_short = (
                            (duration_s < 0.45 or self._valid_frames < 4)
                            if has_sharp_giant_flyby
                            else (duration_s < min_duration_s or self._valid_frames < 14)
                        )
                        # Require organism visibly tracked across >=48% of live frames (or >=48 valid frames = 2.4s+
                        # with >=30% ratio so real 5s+ clips with a quiet outro aren't trashed before trimming!)
                        min_valid_ratio = (
                            0.20 if has_sharp_giant_flyby
                            else (
                                0.30 if self._valid_frames >= 48
                                else (0.44 if (self._habitat_camp_frames >= 14 and self._valid_frames >= 22) else 0.50)
                            )
                        )
                        too_empty = valid_ratio < min_valid_ratio
                        too_blurry = (
                            (peak_focus_val < giant_peak_f_req or med_focus < giant_med_f_req or self._sharp_frames < 3)
                            if has_sharp_giant_flyby
                            else (
                                peak_focus_val < min_peak_focus
                                or med_focus < eff_med_min
                                or self._sharp_frames < 14
                                or sharp_ratio_valid < 0.45
                            )
                        )
                        # Kill sub-resolution pinpoint specks scaled to active objective magnification!
                        if has_sharp_giant_flyby:
                            tiny_phantom = False
                        elif is_hm_obj:
                            tiny_phantom = avg_diam < 5.0 and self._peak_diam_um < 6.5
                        else:
                            tiny_phantom = (
                                (avg_diam < 15.0 and self._peak_diam_um < 18.0)
                                or (avg_diam < 17.5 and self._peak_diam_um < 20.5 and self._max_sharp_microbes < 2)
                            )
                        # Body-diameter-scaled & objective-scaled net-displacement gate:
                        # At 10x (1300 um FOV): 24 um = 35 px; at 40x (325 um FOV): 10.5 um = ~62 px!
                        swim_disp_floor = 10.5 if is_hm_obj else 24.0
                        swim_disp_cap = 36.0 if is_hm_obj else 68.0
                        graze_disp_floor = 16.0 if is_hm_obj else 45.0
                        graze_disp_cap = 45.0 if is_hm_obj else 85.0
                        multi_disp_floor = 9.0 if is_hm_obj else 20.0
                        idle_disp_cap = 30.0 if is_hm_obj else 80.0
                        min_body_disp_um = max(swim_disp_floor, min(swim_disp_cap, avg_diam * 1.15))
                        has_swim_motion = (
                            self._active_frames >= 12
                            and avg_speed >= (4.8 if is_hm_obj else 7.5)
                            and (self._max_net_disp_um >= min_body_disp_um or self._stage_travel_deg >= 1.2)
                        )
                        has_grazing_motion = (
                            self._active_frames >= (18 if is_hm_obj else 24)
                            and avg_speed >= (2.6 if is_hm_obj else 3.8)
                            and med_focus >= eff_med_min
                            and self._sharp_frames >= (16 if is_hm_obj else 22)
                            and self._max_net_disp_um >= max(graze_disp_floor, min(graze_disp_cap, avg_diam * 1.35))
                        )
                        has_amoeba_motion = (
                            avg_diam >= (18.0 if is_hm_obj else 36.0)
                            and med_focus >= (eff_med_min * 1.15)
                            and self._sharp_frames >= 25
                            and self._active_frames >= 10
                            and self._max_net_disp_um >= max(12.0 if is_hm_obj else 28.0, min(swim_disp_cap, avg_diam * 1.15))
                        )
                        has_multi_scene = (
                            self._max_sharp_microbes >= 2
                            and self._multi_frames >= 14
                            and avg_speed >= (3.2 if is_hm_obj else 4.5)
                            and (self._max_net_disp_um >= max(multi_disp_floor, avg_diam * 1.20) or self._interaction_events >= 1)
                        )
                        has_dramatic_arrival = (
                            self._dramatic_frames >= 6
                            and self._peak_scene_change_pct >= 1.5
                            and self._valid_frames >= 12
                        )
                        has_pulsating_rare = (
                            is_rare_local
                            and pulsating_frames_local >= 6
                            and peak_focus_val >= (min_peak_focus * 0.70)
                        )
                        if has_dramatic_arrival and peak_focus_val >= (min_peak_focus * 0.50):
                            too_blurry = False
                        too_static_hijack = (self._static_bg_frames / max(1, live_n)) >= 0.35 and (not has_dramatic_arrival) and (not has_pulsating_rare)
                        too_idle = (
                            active_ratio_valid < 0.35
                            and self._max_net_disp_um < idle_disp_cap
                            and (not has_amoeba_motion)
                            and (not has_dramatic_arrival)
                            and (not has_pulsating_rare)
                            and self._multi_frames < 14
                        )
                        too_static = (
                            False
                            if has_sharp_giant_flyby
                            else (too_static_hijack or too_idle or (not (has_swim_motion or has_grazing_motion or has_amoeba_motion or has_multi_scene or has_dramatic_arrival or has_pulsating_rare)))
                        )
                    if too_short or too_empty or too_blurry or tiny_phantom or too_static:
                        if too_short:
                            discard_reason = f"too short ({duration_s:.1f}s, valid={self._valid_frames}f)"
                        elif too_empty:
                            discard_reason = f"empty/clipped tail (valid={self._valid_frames}/{live_n})"
                        elif tiny_phantom:
                            discard_reason = f"tiny speck/phantom (D={avg_diam:.1f}um, avgV={avg_speed:.1f})"
                        elif too_blurry:
                            discard_reason = f"soft/blurry (medF={med_focus:.0f}, peakF={peak_focus_val:.0f}, sharpF={self._sharp_frames}/{live_n})"
                        elif (not cinema_tripod_local) and too_static_hijack:
                            discard_reason = f"static debris hijack ({self._static_bg_frames}/{live_n}f rigid bg)"
                        else:
                            discard_reason = f"static (activeF={self._active_frames}, avgV={avg_speed:.1f}, disp={self._max_net_disp_um:.1f}um)"

            auto_tags: list[str] = []
            if macro_reveal_local:
                auto_tags.append("macro_reveal")
                for rt in reveal_tags_local:
                    if rt and rt not in auto_tags:
                        auto_tags.append(rt)
            else:
                if self._stage_travel_deg >= 1.5 and avg_speed >= 28.0:
                    auto_tags.append("high_speed_chase")
                if self._max_sharp_microbes >= 2 and self._multi_frames >= 6:
                    auto_tags.append(f"{self._max_sharp_microbes}x_in_focus")
                if self._close_encounter_frames >= 5:
                    auto_tags.append("close_interaction")
                if self._turn_events >= 2:
                    auto_tags.append("active_maneuvers")
                if self._dramatic_frames >= 6:
                    auto_tags.append("dramatic_arrival")
                if self._habitat_camp_frames >= 14 and self._stage_travel_deg < 0.35:
                    auto_tags.append("habitat_camp")
                if is_rare_local or has_sharp_giant_flyby:
                    if "rare_specimen" not in auto_tags:
                        auto_tags.append("rare_specimen")
                if has_sharp_giant_flyby and "giant_flyby" not in auto_tags:
                    auto_tags.append("giant_flyby")
                if is_rare_local:
                    if (rare_followed_local or self._stage_travel_deg >= 0.35) and "rare_follow" not in auto_tags:
                        auto_tags.append("rare_follow")
                    if duration_s >= RARE_LONG_FOLLOW_THRESHOLD_S and "rare_long_follow" not in auto_tags:
                        auto_tags.append("rare_long_follow")
            if enc_size_local[0] >= 1900 and "1080p" not in auto_tags:
                auto_tags.append("1080p")

            wq = self._write_q
            wt = self._write_thread
            self._write_q = None
            self._write_thread = None
            self._writer = None
            self._enhance_fn = None
            self._enhance_still_fn = None
            self._best_reveal_bgr = None
            self._best_reveal_focus = -1.0
            self._capture_mode = "standard"
            self._allow_intentional_pan = False
            self._reveal_tags = []
            self._is_rare_specimen = False
            self._rare_reason = ""
            self._max_duration_s = STANDARD_MAX_RECORD_DURATION_S
            self._idle_grace_s = STANDARD_IDLE_GRACE_S
            self._rare_followed_xy = False
            self._pulsating_frames = 0
            self._giant_flyby_frames = 0
            if self._telemetry_fp is not None:
                try:
                    self._telemetry_fp.flush()
                    self._telemetry_fp.close()
                except Exception:
                    pass
                self._telemetry_fp = None
            self._active_id = None

            if wq is not None:
                # If discarding a poor clip, drop remaining queued frames immediately so encoder exits in <20ms!
                if discard_reason is not None:
                    while True:
                        try:
                            wq.get_nowait()
                        except queue.Empty:
                            break
                try:
                    wq.put(None, timeout=2.0)
                except Exception:
                    pass

            def _complete_io() -> Optional[dict]:
                if wt is not None:
                    try:
                        wt.join(timeout=45.0)
                    except Exception:
                        pass
                if discard_reason is not None:
                    if raw_capture_local is not None and raw_capture_local.exists():
                        raw_capture_local.unlink(missing_ok=True)
                    self.catalog.delete_encounter(enc_id)
                    disc_pre = {
                        "id": enc_id,
                        "discarded": True,
                        "reason": discard_reason,
                        "duration_s": round(duration_s, 2),
                        "peak_focus": round(peak_focus_val, 1),
                        "avg_speed_um_s": round(avg_speed, 1),
                    }
                    self._append_clip_audit(disc_pre)
                    return disc_pre
                final_duration_s = duration_s
                final_frames = frames
                final_peak_focus = peak_focus_val
                final_smooth = live_smoothness
                did_stab = False
                after_max_step = 0.0
                final_tags = list(auto_tags)
                final_max_sharp = int(max_sharp_val)
                final_interact = int(interact_val)
                cinema_done = False

                # Flush final sharpest native frame + 16:9 center-focused thumbnail for Macro Reveal clips
                if macro_reveal_local and best_reveal_bgr_local is not None:
                    try:
                        save_macro_reveal_stills(
                            best_reveal_bgr_local,
                            best_frame_local,
                            best_crop_local,
                            still_fn=still_fn_local,
                        )
                    except Exception:
                        pass

                # Studio Tripod 1080p Cinema Auto-Director (v6.0): streaming low-RAM foreground-only auto-trim +
                # adaptive wide (1.00x) vs macro (1.40x-2.50x) framing rendered uniformly at 1920x1080 Full HD!
                if (
                    (not macro_reveal_local)
                    and cinema_tripod_local
                    and raw_capture_local is not None
                    and raw_capture_local.exists()
                    and video_path_local is not None
                ):
                    try:
                        c_res = cinema_polish_tripod_clip(
                            raw_capture_local,
                            video_path_local,
                            best_frame_path=best_frame_local,
                            best_crop_path=best_crop_local,
                            out_size=(1920, 1080),
                            min_active_s=max(2.0, min_duration_s),
                            max_zoom=(1.25 if obj_local in ("40x", "100x") else 1.45),
                            allow_short_giant_flyby=has_sharp_giant_flyby,
                        )
                    finally:
                        try:
                            raw_capture_local.unlink(missing_ok=True)
                        except Exception:
                            pass
                    if not c_res.get("ok"):
                        self.catalog.delete_encounter(enc_id)
                        disc_d = {
                            "id": enc_id,
                            "discarded": True,
                            "reason": f"cinema_polish: {c_res.get('reason', 'failed')}",
                            "duration_s": round(duration_s, 2),
                            "peak_focus": round(peak_focus_val, 1),
                            "avg_speed_um_s": round(avg_speed, 1),
                        }
                        self._append_clip_audit(disc_d)
                        if on_discard is not None:
                            try:
                                on_discard(disc_d)
                            except Exception:
                                pass
                        return disc_d
                    cinema_done = True
                    final_duration_s = float(c_res.get("trimmed_duration_s", duration_s))
                    final_frames = int(c_res.get("trimmed_frames", frames))
                    final_peak_focus = max(final_peak_focus, float(c_res.get("peak_fg_sharp", 0.0)))
                    final_smooth = float(c_res.get("smoothness_after", 100.0))
                    after_max_step = float(c_res.get("max_step_px", 0.0))
                    c_mode = str(c_res.get("cinema_mode", "tripod_fixed"))
                    if f"cinema_{c_mode}" not in final_tags:
                        final_tags.append(f"cinema_{c_mode}")
                    c_z_val = float(c_res.get("cinema_zoom", 1.0))
                    if c_z_val <= 1.18 and "cinema_wide" not in final_tags:
                        final_tags.append("cinema_wide")
                    elif c_z_val >= 1.55 and "cinema_macro" not in final_tags:
                        final_tags.append("cinema_macro")
                    if int(c_res.get("output_width", 0)) >= 1920 and "1080p" not in final_tags:
                        final_tags.append("1080p")
                    verified_blobs = max(1, int(c_res.get("max_blobs", 1)))
                    final_max_sharp = verified_blobs
                    # Keep multi/interaction tags 100% honest to the final cropped living tracks!
                    final_tags = [t for t in final_tags if not t.endswith("x_in_focus")]
                    if verified_blobs >= 2:
                        final_tags.append(f"{verified_blobs}x_in_focus")
                        if "multi_fg" not in final_tags:
                            final_tags.append("multi_fg")
                    if c_res.get("cinema_ensemble") and "cinema_ensemble" not in final_tags:
                        final_tags.append("cinema_ensemble")
                    if c_res.get("close_interaction"):
                        final_interact = max(1, final_interact)
                        if "close_interaction" not in final_tags:
                            final_tags.append("close_interaction")
                    if c_res.get("giant_flyby"):
                        if "giant_flyby" not in final_tags:
                            final_tags.append("giant_flyby")
                        if "rare_specimen" not in final_tags:
                            final_tags.append("rare_specimen")

                # Pixel-level pre-save rigid-alignment check on ALL stationary/habitat clips (>=1.5s, including cinema_done!):
                # rejects static darkfield debris / faint filament clips (e.g. ncc=0.95, blob=8px) before saving!
                if (
                    (not macro_reveal_local)
                    and discard_if_poor
                    and final_duration_s >= 1.5
                    and stage_travel_local < 1.5
                    and video_path_local is not None
                    and video_path_local.exists()
                ):
                    try:
                        living_ok, rig_ncc, rig_blob = verify_clip_living_motion(video_path_local)
                        if not living_ok:
                            self.catalog.delete_encounter(enc_id)
                            disc_r = {
                                "id": enc_id,
                                "discarded": True,
                                "reason": f"static rigid scene (aligned_ncc={rig_ncc:.2f}, max_blob={rig_blob}px)",
                                "duration_s": round(final_duration_s, 2),
                                "peak_focus": round(final_peak_focus, 1),
                                "avg_speed_um_s": round(avg_speed, 1),
                            }
                            self._append_clip_audit(disc_r)
                            if on_discard is not None:
                                try:
                                    on_discard(disc_r)
                                except Exception:
                                    pass
                            return disc_r
                    except Exception:
                        pass
                if (not macro_reveal_local) and (not cinema_done) and auto_stabilize and video_path_local is not None and video_path_local.exists():
                    try:
                        # Smooth motorized follow shots get extra-silky Gaussian steadycam smoothing (sigma=9.5)
                        is_follow_pan = stage_travel_local >= 0.45
                        st_res = stabilize_video_file(
                            video_path_local,
                            smooth_sigma=9.5 if is_follow_pan else 8.0,
                            max_crop_frac=0.085 if is_follow_pan else 0.075,
                            trigger_below=95.0 if is_follow_pan else 91.0,
                            force=False,
                        )
                        final_smooth = float(st_res.get("smoothness_after", final_smooth))
                        did_stab = bool(st_res.get("stabilized", False))
                        after_m = st_res.get("after_metrics") or st_res.get("before_metrics") or {}
                        after_max_step = float(after_m.get("max_step_px", 0.0) or 0.0)
                        if is_follow_pan and final_smooth >= 78.0 and "smooth_follow" not in final_tags:
                            final_tags.append("smooth_follow")
                    except Exception:
                        pass
                # Hard post-stabilize cinema smoothness gate: auto-discard violently shaking / jumping chase clips!
                # (Never triggers on cinema_done motionless-tripod clips where physical stage moved 0.00 deg!)
                if (not macro_reveal_local) and (not cinema_done) and discard_if_poor and auto_stabilize and (final_smooth < 52.0 or after_max_step > 26.0):
                    self.catalog.delete_encounter(enc_id)
                    disc_s = {
                        "id": enc_id,
                        "discarded": True,
                        "reason": f"violent shake/jump (S={final_smooth:.1f}, maxStep={after_max_step:.1f}px)",
                        "duration_s": round(final_duration_s, 2),
                        "peak_focus": round(final_peak_focus, 1),
                        "avg_speed_um_s": round(avg_speed, 1),
                    }
                    self._append_clip_audit(disc_s)
                    if on_discard is not None:
                        try:
                            on_discard(disc_s)
                        except Exception:
                            pass
                    return disc_s
                if macro_reveal_local and video_path_local is not None and video_path_local.exists():
                    mr_grade = grade_macro_reveal_clip(
                        video_path_local,
                        peak_focus=final_peak_focus,
                        med_focus=med_focus,
                        duration_s=final_duration_s,
                        enc_w=enc_size_local[0],
                        fallback_smoothness=final_smooth,
                    )
                    final_quality = float(mr_grade["quality_score"])
                    final_smooth = float(mr_grade["smoothness_score"])
                    after_max_step = float(mr_grade.get("max_step_px", after_max_step))
                    final_max_sharp = max(1, final_max_sharp)
                else:
                    final_quality = _apply_smoothness_grade(final_smooth)
                    if video_path_local is not None and video_path_local.exists():
                        try:
                            gq = grade_clip_video_quality(video_path_local, is_tripod_hint=cinema_done)
                            if gq.get("ok") and (
                                cinema_done
                                or (gq.get("living_ok") and int((gq.get("hero") or {}).get("anch", 0)) >= 4)
                            ):
                                final_quality = float(gq["quality_score"])
                                if cinema_done:
                                    final_smooth = max(final_smooth, float(gq["smoothness_score"]))
                                if gq.get("living_count") is not None:
                                    final_max_sharp = max(0, int(gq["living_count"]))
                                    final_tags = [t for t in final_tags if not str(t).endswith("x_in_focus")]
                                    if final_max_sharp >= 2:
                                        final_tags.append(f"{final_max_sharp}x_in_focus")
                        except Exception:
                            pass
                if did_stab and "stabilized" not in final_tags:
                    final_tags.append("stabilized")
                if final_smooth >= 86.0 and "cinema_smooth" not in final_tags:
                    final_tags.append("cinema_smooth")
                if is_rare_local:
                    if "rare_specimen" not in final_tags:
                        final_tags.append("rare_specimen")
                    if (rare_followed_local or stage_travel_local >= 0.35) and "rare_follow" not in final_tags:
                        final_tags.append("rare_follow")
                    if final_duration_s >= RARE_LONG_FOLLOW_THRESHOLD_S and "rare_long_follow" not in final_tags:
                        final_tags.append("rare_long_follow")
                    elif final_duration_s < RARE_LONG_FOLLOW_THRESHOLD_S and "rare_long_follow" in final_tags:
                        final_tags.remove("rare_long_follow")
                self.catalog.finish_encounter(
                    enc_id=enc_id,
                    ended_at=datetime.now().isoformat(timespec="seconds"),
                    duration_s=final_duration_s,
                    frame_count=final_frames,
                    peak_focus=final_peak_focus,
                    avg_speed_um_s=avg_speed,
                    equiv_diam_um=avg_diam,
                    quality_score=final_quality,
                    sharp_frames=sharp_frames_val,
                    active_frames=active_frames_val,
                    max_sharp_microbes=final_max_sharp,
                    multi_frames=multi_frames_val,
                    interaction_events=final_interact,
                    behavior_tags=final_tags if final_tags else None,
                    smoothness_score=final_smooth,
                    stabilized=did_stab,
                )
                saved = self.catalog.get_encounter(enc_id)
                try:
                    self.catalog.enqueue_web_mp4(enc_id)
                except Exception:
                    pass
                self._append_clip_audit(
                    {
                        "id": enc_id,
                        "discarded": False,
                        "reason": "saved",
                        "duration_s": round(final_duration_s, 2),
                        "peak_focus": round(final_peak_focus, 1),
                        "quality_score": round(final_quality, 1),
                        "smoothness_score": round(final_smooth, 1),
                        "org_count": int(final_max_sharp),
                        "cinema_done": bool(cinema_done),
                        "max_step_px": round(after_max_step, 2),
                    }
                )
                if on_complete is not None and saved is not None:
                    try:
                        on_complete(saved)
                    except Exception:
                        pass
                return saved

            if async_finalize:
                ft = threading.Thread(target=_complete_io, name=f"autoscope-fin-{enc_id}", daemon=True)
                ft.start()
                self._finalizer_threads = [t for t in self._finalizer_threads if t.is_alive()]
                self._finalizer_threads.append(ft)
                if discard_reason is not None:
                    return {
                        "id": enc_id,
                        "discarded": True,
                        "reason": discard_reason,
                        "duration_s": round(duration_s, 2),
                        "peak_focus": round(peak_focus_val, 1),
                        "avg_speed_um_s": round(avg_speed, 1),
                    }
                return {
                    "id": enc_id,
                    "discarded": False,
                    "finalizing": True,
                    "duration_s": round(duration_s, 2),
                    "frame_count": int(frames),
                    "peak_focus": round(peak_focus_val, 1),
                    "avg_speed_um_s": round(avg_speed, 1),
                    "quality_score": round(quality, 3),
                    "behavior_tags": auto_tags,
                }

            return _complete_io()
