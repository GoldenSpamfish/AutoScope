"""Z-Dive Lucky-Focus & Motion-Gated Extended Depth-of-Field (EDF) Photo Mode.

Performs a fast (~2-3s) unidirectional micro-dive in Z while streaming native 1080p
frames at full camera framerate, then produces TWO complementary still masters from
the exact same burst:
  1. Lucky-Focus Best Frame (`best`): single sharpest native frame on the locked
     subject/ROI (zero motion ghosting even on rapid ciliates!).
  2. Motion-Gated EDF All-Focus (`edf`): Laplacian-energy focus fusion across all
     depth slices for static/slow biological structures (diatoms, flocs, multi-depth
     organisms), while gating rapidly swimming pixels cleanly to the single sharpest
     Lucky frame so fast swimmers stay crisp without double-exposure trails!

Both masters are saved in RAW so any post-filter (Darkfield, Raw, Brightfield,
DIC 3D, Rheinberg) can be toggled non-destructively after capture.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.hardware.camera import CameraController
from app.hardware.dynamixel import DynamixelStageController
from app.vision.autonomy import AutonomyController
from app.vision.photo_enhance import (
    compose_gallery_still,
    is_already_darkfield,
    render_photo_look,
    score_biological_frame,
    upscale_clean_photo,
)

DEFAULT_PHOTOS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "photos"
VALID_PHOTO_LOOKS = ("raw", "brightfield", "darkfield", "dic", "rheinberg")
_SAFE_PHOTO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")


def _score_photo_frame(
    bgr: np.ndarray,
    objective: str = "10x",
    roi_norm: Optional[tuple[float, float, float, float]] = None,
) -> tuple[float, float, float]:
    """Score a candidate Z-dive burst frame -> (combined_score, vollath_f4, focus_metric).

    Uses foreground biological sharpness at high resolution with background noise-floor gating,
    specular saturation-clipping guard, diffuser rejection, and automatic subject ROI detection
    when `roi_norm` is None.
    """
    res = score_biological_frame(bgr, objective=objective, roi_norm=roi_norm)
    return float(res["combined_score"]), float(res["vollath_f4"]), float(res["focus_score"])


def _align_slice_to_ref(
    ref_gray: np.ndarray,
    mov_bgr: np.ndarray,
    max_shift_px: float = 12.0,
) -> tuple[np.ndarray, float]:
    """Sub-pixel XY translation alignment of a Z-dive slice to the Lucky-Focus reference frame.

    Eliminates lateral Z-stage shaft wobble across slices before EDF focus fusion. Skips warping
    when shift is negligible (< 0.08 px) or correlation drops.
    """
    h, w = ref_gray.shape[:2]
    if h < 48 or w < 48:
        return mov_bgr, 0.0
    mov_gray = cv2.cvtColor(mov_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Downscale large frames for fast sub-pixel phase correlation (< 2 ms)
    sc = 1.0
    if max(h, w) > 640:
        sc = 640.0 / float(max(h, w))
        rg = cv2.resize(ref_gray, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        mg = cv2.resize(mov_gray, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
    else:
        rg, mg = ref_gray, mov_gray

    rh, rw = rg.shape[:2]
    r_hp = rg - cv2.GaussianBlur(rg, (15, 15), 0)
    m_hp = mg - cv2.GaussianBlur(mg, (15, 15), 0)
    hann = cv2.createHanningWindow((rw, rh), cv2.CV_32F)
    (dx_s, dy_s), resp = cv2.phaseCorrelate(m_hp * hann, r_hp * hann)
    dx, dy = float(dx_s) / sc, float(dy_s) / sc
    mag = float(np.hypot(dx, dy))
    if resp < 0.08 or mag < 0.08 or mag > max_shift_px:
        return mov_bgr, 0.0

    # Verify shift sign via NCC on high-pass luma so alignment can never worsen registration
    def _ncc_at(sx: float, sy: float) -> float:
        M = np.array([[1.0, 0.0, sx * sc], [0.0, 1.0, sy * sc]], dtype=np.float32)
        wm = cv2.warpAffine(m_hp, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        my, mx = max(2, rh // 8), max(2, rw // 8)
        a = r_hp[my : rh - my, mx : rw - mx]
        b = wm[my : rh - my, mx : rw - mx]
        den = float(np.sqrt(np.sum(a * a) * np.sum(b * b))) + 1e-6
        return float(np.sum(a * b)) / den

    ncc0 = _ncc_at(0.0, 0.0)
    ncc_pos = _ncc_at(dx, dy)
    ncc_neg = _ncc_at(-dx, -dy)
    if ncc_pos >= ncc_neg and ncc_pos > ncc0 + 0.005:
        bx, by = dx, dy
    elif ncc_neg > ncc_pos and ncc_neg > ncc0 + 0.005:
        bx, by = -dx, -dy
    else:
        return mov_bgr, 0.0

    M_full = np.array([[1.0, 0.0, bx], [0.0, 1.0, by]], dtype=np.float32)
    aligned = cv2.warpAffine(
        mov_bgr,
        M_full,
        (w, h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned, float(np.hypot(bx, by))


def fuse_motion_gated_edf(
    frames_bgr: list[np.ndarray],
    z_degs: list[float],
    objective: str = "10x",
    roi_norm: Optional[tuple[float, float, float, float]] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Select the sharpest Lucky-Focus frame AND synthesize a Motion-Gated EDF all-focus image.

    Returns `(best_frame_bgr, edf_frame_bgr, metrics)` at the exact input frame resolution.
    """
    if not frames_bgr:
        raise ValueError("No frames supplied for Z-Dive photo fusion.")
    n_frames = len(frames_bgr)
    if len(z_degs) != n_frames:
        z_degs = [0.0] * n_frames

    detailed = [score_biological_frame(im, objective=objective, roi_norm=roi_norm) for im in frames_bgr]
    best_idx = max(range(n_frames), key=lambda i: detailed[i]["combined_score"])
    best_frame = frames_bgr[best_idx].copy()
    best_info = detailed[best_idx]
    best_vf4 = float(best_info["vollath_f4"])
    best_fsc = float(best_info["focus_score"])
    best_z = float(z_degs[best_idx])

    if n_frames == 1:
        metrics = {
            "n_frames": 1,
            "best_idx": 0,
            "best_z_deg": round(best_z, 2),
            "z_span_deg": 0.0,
            "peak_vollath_f4": round(best_vf4, 3),
            "peak_focus": round(best_fsc, 1),
            "edf_gain_pct": 0.0,
            "motion_gated_pct": 0.0,
            "depth_slices_used": 1,
            "aligned_max_shift_px": 0.0,
            "fg_sat_frac": float(best_info["fg_sat_frac"]),
            "subject_bbox": list(best_info["subject_bbox"]) if best_info["subject_bbox"] else None,
        }
        return best_frame, best_frame.copy(), metrics

    # Select up to 11 well-spaced slices (always including the exact Lucky-Focus best frame)
    if n_frames > 11:
        pick_idx = sorted(set(np.linspace(0, n_frames - 1, 11).round().astype(int).tolist() + [best_idx]))
    else:
        pick_idx = list(range(n_frames))
    best_sub_pos = pick_idx.index(best_idx)

    # Sub-pixel XY align all chosen Z-dive slices onto the Lucky-Focus reference frame so stage
    # wobble never creates double-edge blur or negative EDF sharpness gain!
    ref_gray = cv2.cvtColor(best_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sub_frames: list[np.ndarray] = []
    max_shift_px = 0.0
    for idx in pick_idx:
        if idx == best_idx:
            sub_frames.append(best_frame)
        else:
            aligned, sh = _align_slice_to_ref(ref_gray, frames_bgr[idx], max_shift_px=12.0)
            sub_frames.append(aligned)
            if sh > max_shift_px:
                max_shift_px = sh

    # Compute noise-floor-gated & saturation-guarded local sharpness energy for each aligned slice.
    energies: list[np.ndarray] = []
    grays_blur: list[np.ndarray] = []
    for im in sub_frames:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_sm = cv2.GaussianBlur(g, (3, 3), 0.7)
        lap = cv2.Laplacian(g_sm, cv2.CV_32F, ksize=3)
        gx = cv2.Sobel(g_sm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_sm, cv2.CV_32F, 0, 1, ksize=3)
        raw_en = lap * lap + 0.35 * (gx * gx + gy * gy)

        # Estimate quiet-water noise floor via MAD and subtract so darkfield ISO snow doesn't hijack weights
        hp = g - g_sm
        n_sig = float(np.median(np.abs(hp - float(np.median(hp))))) * 1.4826 * 1.35
        noise_en = (n_sig * 3.8) ** 2
        clean_en = np.maximum(0.0, raw_en - noise_en)

        # Suppress specular clipped glare pixels (>= 248) so blown-out bubble reflections never dominate
        max_ch = np.max(im, axis=2)
        sat = max_ch >= 248
        if np.any(sat):
            sat_d = cv2.dilate(sat.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            clean_en = np.where(sat_d, clean_en * 0.10, clean_en)

        en = cv2.GaussianBlur(clean_en, (13, 13), 0)
        energies.append(en)
        # Coarse 25x25 integrated flux preserves total brightness of static Z-defocusing structures
        # (conservation of optical flux!), whereas a fast lateral swimmer appearing in only 1-2
        # slices breaks coarse local flux conservation cleanly!
        grays_blur.append(cv2.GaussianBlur(g, (25, 25), 0))

    # Flux-conservation motion gate: catches transient fast swimmers without ever carving false
    # dark moats around static multi-depth organisms/flocs going in and out of Z focus!
    g_stack = np.stack(grays_blur, axis=0)
    g_med = np.median(g_stack, axis=0)
    abs_dev = np.abs(g_stack - g_med[None, :, :])
    transient_dev = np.max(abs_dev, axis=0)
    g_p75 = np.percentile(abs_dev, 75, axis=0)
    motion_raw = ((transient_dev >= 14.0) & (g_p75 < transient_dev * 0.35)).astype(np.float32)
    motion_mask = cv2.GaussianBlur(
        cv2.dilate(motion_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))),
        (17, 17),
        0,
    )
    motion_mask = np.clip(motion_mask, 0.0, 1.0)
    motion_gated_pct = float(np.mean(motion_mask > 0.35) * 100.0)

    en_stack = np.stack(energies, axis=0)
    en_max = np.max(en_stack, axis=0, keepdims=True)

    # Sharp focus-plane selection in active foreground regions (power 6 suppresses out-of-focus halos!)
    # while blending aligned quiet-water slices evenly to reduce darkfield background shot noise!
    rel_en = en_stack / np.maximum(en_max, 1e-6)
    rel_gated = np.where(rel_en >= 0.42, rel_en, 0.0)
    w_fg = np.power(rel_gated, 6.0)
    w_fg_sum = np.sum(w_fg, axis=0, keepdims=True)
    w_fg_norm = np.where(
        w_fg_sum > 1e-6,
        w_fg / np.maximum(w_fg_sum, 1e-6),
        (en_stack >= en_max * 0.999).astype(np.float32),
    )
    w_fg_norm = w_fg_norm / np.maximum(np.sum(w_fg_norm, axis=0, keepdims=True), 1e-6)

    # Smooth transition mask between quiet water (en_max near 0 -> temporal noise-averaging)
    # and active biological structure (en_max > 24 -> crisp sharpest-slice fusion)
    fg_activity = np.clip((en_max[0] - 8.0) / 42.0, 0.0, 1.0)
    fg_activity = cv2.GaussianBlur(fg_activity, (11, 11), 0)
    w_uniform = np.full_like(w_fg_norm, 1.0 / float(len(sub_frames)))
    w_norm = w_fg_norm * fg_activity[None, :, :] + w_uniform * (1.0 - fg_activity[None, :, :])
    w_norm = w_norm / np.maximum(np.sum(w_norm, axis=0, keepdims=True), 1e-6)

    # Equalize per-slice background median to the best frame so Z-dependent condenser stray-light
    # drift never creates dark/bright patch seams across EDF focus boundaries!
    best_med_bgr = np.median(best_frame[::8, ::8].reshape(-1, 3), axis=0).astype(np.float32)
    acc = np.zeros_like(best_frame, dtype=np.float32)
    for k, im in enumerate(sub_frames):
        im_f = im.astype(np.float32)
        s_med = np.median(im[::8, ::8].reshape(-1, 3), axis=0).astype(np.float32)
        im_f = np.clip(im_f + np.clip(best_med_bgr - s_med, -14.0, 14.0)[None, None, :], 0.0, 255.0)
        acc += im_f * w_norm[k, :, :, None]

    # Blend motion-gated transient swimmer regions smoothly back to the crisp single Lucky frame
    best_f = best_frame.astype(np.float32)
    fused_f = acc * (1.0 - motion_mask[:, :, None]) + best_f * motion_mask[:, :, None]
    edf_frame = np.clip(fused_f, 0.0, 255.0).astype(np.uint8)

    # Measure multi-depth sharpness gain of EDF over the single sharpest frame!
    edf_info = score_biological_frame(edf_frame, objective=objective, roi_norm=None)
    single_info = score_biological_frame(best_frame, objective=objective, roi_norm=None)
    edf_vf4 = float(edf_info["vollath_f4"])
    single_vf4 = float(single_info["vollath_f4"])
    edf_gain_pct = ((edf_vf4 - single_vf4) / max(0.05, single_vf4)) * 100.0 if single_vf4 > 0.01 else 0.0

    # Count distinct slices contributing >=5% of active foreground area
    dom_slice = np.argmax(w_fg_norm, axis=0)
    active_slices = sum(1 for k in range(len(sub_frames)) if float(np.mean(dom_slice == k)) >= 0.05)

    metrics = {
        "n_frames": n_frames,
        "best_idx": best_idx,
        "best_z_deg": round(best_z, 2),
        "z_span_deg": round(float(max(z_degs) - min(z_degs)), 2),
        "peak_vollath_f4": round(best_vf4, 3),
        "edf_vollath_f4": round(edf_vf4, 3),
        "peak_focus": round(best_fsc, 1),
        "edf_gain_pct": round(edf_gain_pct, 1),
        "motion_gated_pct": round(motion_gated_pct, 2),
        "depth_slices_used": max(1, active_slices),
        "best_sub_idx": best_sub_pos,
        "aligned_max_shift_px": round(max_shift_px, 2),
        "fg_sat_frac": float(best_info["fg_sat_frac"]),
        "subject_bbox": list(best_info["subject_bbox"]) if best_info["subject_bbox"] else None,
    }
    return best_frame, edf_frame, metrics


class PhotoCapturer:
    """Manages Z-Dive Lucky-Focus & Motion-Gated EDF high-res still photo captures."""

    def __init__(
        self,
        camera: CameraController,
        stage: DynamixelStageController,
        autonomy: AutonomyController,
        photos_dir: Optional[Path] = None,
    ) -> None:
        self.camera = camera
        self.stage = stage
        self.autonomy = autonomy
        self.photos_dir = Path(photos_dir) if photos_dir else DEFAULT_PHOTOS_DIR
        self.photos_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._busy = False

    def list_photos(self, limit: int = 60) -> list[dict]:
        out: list[dict] = []
        if not self.photos_dir.exists():
            return out
        for d in sorted(self.photos_dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            mp = d / "meta.json"
            if not mp.exists():
                continue
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                data["id"] = d.name
                out.append(data)
                if len(out) >= limit:
                    break
            except Exception:
                continue
        return out

    def get_photo_meta(self, photo_id: str) -> Optional[dict]:
        if not _SAFE_PHOTO_ID_RE.fullmatch(str(photo_id or "")):
            return None
        d = (self.photos_dir / photo_id).resolve()
        if d.parent != self.photos_dir.resolve():
            return None
        mp = d / "meta.json"
        if not mp.exists():
            return None
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            data["id"] = photo_id
            return data
        except Exception:
            return None

    def get_photo_image_path(
        self,
        photo_id: str,
        variant: str = "edf",
        look: Optional[str] = None,
    ) -> Optional[Path]:
        if not _SAFE_PHOTO_ID_RE.fullmatch(str(photo_id or "")):
            return None
        d = (self.photos_dir / photo_id).resolve()
        if d.parent != self.photos_dir.resolve() or not d.exists():
            return None
        v_key = "best" if (variant or "").strip().lower() == "best" else "edf"
        raw_src = d / f"photo_{v_key}_raw.jpg"
        if not raw_src.exists():
            raw_src = d / "photo_best_raw.jpg"
        if not raw_src.exists():
            return None

        meta = self.get_photo_meta(photo_id) or {}
        req_look = (look or "").strip().lower()
        if not req_look:
            req_look = str(meta.get("default_look") or "darkfield").lower()
        if req_look not in VALID_PHOTO_LOOKS:
            req_look = "raw"
        if req_look == "raw":
            return raw_src

        # Guard against double-darkfielding already-obsidian darkfield stills
        source_mode = str(meta.get("source_mode") or "").strip().lower()
        source_is_df = source_mode == "darkfield_rendered" or bool(meta.get("native_darkfield"))

        styled_path = d / f"photo_{v_key}_{req_look}.jpg"
        if styled_path.exists():
            return styled_path

        with self._render_lock:
            if styled_path.exists():
                return styled_path
            raw_bgr = cv2.imread(str(raw_src))
            if raw_bgr is None:
                return None
            if not source_is_df and source_mode != "camera_raw":
                source_is_df = is_already_darkfield(raw_bgr)
            if source_is_df and req_look == "darkfield":
                return raw_src
            styled = render_photo_look(raw_bgr, look_mode=req_look, source_is_darkfield=source_is_df)
            cv2.imwrite(str(styled_path), styled, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return styled_path if styled_path.exists() else raw_src

    def delete_photo(self, photo_id: str) -> bool:
        d = (self.photos_dir / photo_id).resolve()
        if d.parent != self.photos_dir.resolve() or not d.exists():
            return False
        shutil.rmtree(d, ignore_errors=True)
        return True

    def capture_z_dive(
        self,
        span_deg: float = 18.0,
        look_mode: Optional[str] = None,
        roi_norm: Optional[tuple[float, float, float, float]] = None,
        note: str = "",
        return_to_best: bool = True,
    ) -> dict:
        """Execute a smooth ~2.5s unidirectional Z micro-dive burst and save Lucky-Focus + Motion-Gated EDF stills."""
        if not self.camera.get_status().get("streaming"):
            raise RuntimeError("Start the OpenCV camera feed before capturing a Z-Dive Photo.")
        if not self.stage.get_status().get("connected"):
            raise RuntimeError("Connect the U2D2 stage controller before capturing a Z-Dive Photo.")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("A Z-Dive Photo capture is already in progress.")

        prev_vision = self.autonomy.get_status()
        prev_hold = bool((prev_vision.get("focus") or {}).get("hold_enabled"))
        default_look = (look_mode or prev_vision.get("look_mode") or "darkfield").strip().lower()
        if default_look not in VALID_PHOTO_LOOKS:
            default_look = "darkfield"

        try:
            self._busy = True
            if prev_hold:
                self.autonomy.set_hold_focus(False)
            self.autonomy.set_ai_control(True, "Z-Dive Lucky/EDF Photo Capture")

            st = self.stage.get_status()
            ax_map = {a["name"]: a for a in st["axes"]}
            obj_name = str(st["calibration"].get("active_objective") or "10x")
            cur_x = float(ax_map["X"]["position_deg"] or 0.0)
            cur_y = float(ax_map["Y"]["position_deg"] or 0.0)
            cur_z = float(ax_map["Z"]["position_deg"] or 0.0)

            z_mn = ax_map["Z"].get("min_deg")
            z_mx = ax_map["Z"].get("max_deg")
            z_lo_lim = float(z_mn) if z_mn is not None else (cur_z - 60.0)
            z_hi_lim = float(z_mx) if z_mx is not None else (cur_z + 60.0)

            eff_span = float(np.clip(span_deg, 4.0, 48.0))
            if obj_name in ("40x", "100x"):
                eff_span = min(eff_span, 12.0)
            z_start = float(np.clip(cur_z - 0.5 * eff_span, z_lo_lim, z_hi_lim))
            z_end = float(np.clip(cur_z + 0.5 * eff_span, z_lo_lim, z_hi_lim))
            if z_end <= z_start + 1.5:
                z_start = float(np.clip(cur_z - 4.0, z_lo_lim, z_hi_lim))
                z_end = float(np.clip(cur_z + 4.0, z_lo_lim, z_hi_lim))

            # Pre-load +Z gear flank cleanly so the upward dive is 100% backlash-free!
            z_pre = float(np.clip(z_start - 6.5, z_lo_lim, z_hi_lim))
            self.stage.move_abs("Z", z_pre)
            self._wait_z_idle(3.0)
            self.stage.move_abs("Z", z_start)
            self._wait_z_idle(2.0)

            # Smooth low-velocity continuous Z-dive spanning 100% of [z_start, z_end] (~2.4s on 10x),
            # recording evenly Z-spaced native 1080p frames so fast 30 FPS cameras never cap early!
            z_vel = 3 if obj_name in ("40x", "100x") else (8 if obj_name == "4x" else 6)
            min_dz_sample = max(0.45, (z_end - z_start) / 28.0)
            frames: list[np.ndarray] = []
            z_samples: list[float] = []
            last_seq = -1
            last_z_cap: Optional[float] = None
            t0 = time.monotonic()

            try:
                self.stage.start_synchronized_glide({"Z": z_end}, {"Z": z_vel}, accel=12)
                deadline = time.monotonic() + max(4.5, (z_end - z_start) / max(1.0, z_vel * 1.1) + 2.8)
                while time.monotonic() < deadline:
                    sq, _ts, frm = self.camera.wait_for_bgr_frame(last_seq, timeout_s=0.10)
                    if sq >= 0 and sq != last_seq and frm is not None:
                        last_seq = sq
                        pos_now = self.stage.get_positions_snapshot()
                        rz = float(pos_now.get("Z") if pos_now.get("Z") is not None else cur_z)
                        if last_z_cap is None or abs(rz - last_z_cap) >= min_dz_sample or abs(rz - z_end) <= 1.0:
                            frames.append(frm.copy())
                            z_samples.append(rz)
                            last_z_cap = rz
                            if len(frames) >= 40:
                                break
                    flags = self.stage.get_motion_flags()
                    pos_c = self.stage.get_positions_snapshot()
                    rz_c = float(pos_c.get("Z") if pos_c.get("Z") is not None else z_end)
                    if (not flags.get("Z")) and abs(rz_c - z_end) <= 1.2 and len(frames) >= 4:
                        break
            finally:
                try:
                    self.stage.restore_axis_profiles(("Z",))
                except Exception:
                    pass

            if not frames:
                _s, _t, f0 = self.camera.get_latest_bgr()
                if f0 is None:
                    raise RuntimeError("Camera produced no frames during Z-Dive capture.")
                frames = [f0.copy()]
                z_samples = [cur_z]

            best_raw, edf_raw, metrics = fuse_motion_gated_edf(
                frames, z_samples, objective=obj_name, roi_norm=roi_norm
            )

            # Ensure uniform >= 1920x1080 publication-grade output resolution AND clean macro framing
            # when an explicit tight ROI is pinned!
            bh0, bw0 = best_raw.shape[:2]
            if roi_norm is not None and len(roi_norm) == 4:
                rx0 = max(0, min(bw0 - 32, int(round(float(roi_norm[0]) * bw0))))
                ry0 = max(0, min(bh0 - 32, int(round(float(roi_norm[1]) * bh0))))
                rx1 = max(rx0 + 32, min(bw0, int(round(float(roi_norm[2]) * bw0))))
                ry1 = max(ry0 + 32, min(bh0, int(round(float(roi_norm[3]) * bh0))))
                if (rx1 - rx0) < bw0 * 0.78 or (ry1 - ry0) < bh0 * 0.78:
                    best_raw = compose_gallery_still(
                        best_raw,
                        (rx0, ry0, rx1 - rx0, ry1 - ry0),
                        out_size=(max(1920, bw0), max(1080, bh0)),
                        target_height_frac=0.42,
                        max_total_upscale=3.6,
                        native_scale_already=1.0,
                        is_darkfield=default_look == "darkfield",
                    )
            best_raw = upscale_clean_photo(best_raw, min_width=1920, min_height=1080)
            edf_raw = upscale_clean_photo(edf_raw, min_width=1920, min_height=1080)

            # Return stage cleanly to exact sharpest focal plane (+Z preloaded!)
            if return_to_best:
                best_z = float(metrics["best_z_deg"])
                self.stage.move_abs("Z", float(np.clip(best_z - 6.5, z_lo_lim, z_hi_lim)))
                self._wait_z_idle(2.5)
                self.stage.move_abs("Z", float(np.clip(best_z, z_lo_lim, z_hi_lim)))
                self._wait_z_idle(2.5)

            photo_id = f"photo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            pdir = self.photos_dir / photo_id
            pdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(pdir / "photo_best_raw.jpg"), best_raw, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            cv2.imwrite(str(pdir / "photo_edf_raw.jpg"), edf_raw, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            if default_look != "raw":
                for v_key, raw_im in (("best", best_raw), ("edf", edf_raw)):
                    st_im = render_photo_look(raw_im, look_mode=default_look, source_is_darkfield=False)
                    cv2.imwrite(str(pdir / f"photo_{v_key}_{default_look}.jpg"), st_im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            h_im, w_im = best_raw.shape[:2]
            meta = {
                "id": photo_id,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "objective": obj_name,
                "default_look": default_look,
                "source_mode": "camera_raw",
                "width_px": w_im,
                "height_px": h_im,
                "x_deg": round(cur_x, 2),
                "y_deg": round(cur_y, 2),
                "start_z_deg": round(cur_z, 2),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "note": note.strip()[:200],
                **metrics,
            }
            (pdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return meta
        finally:
            self._busy = False
            try:
                self.autonomy.set_ai_control(False, "")
                if prev_hold:
                    self.autonomy.set_hold_focus(True)
            except Exception:
                pass
            self._lock.release()

    def _wait_z_idle(self, timeout_s: float = 3.0) -> None:
        time.sleep(0.12)
        t0 = time.monotonic()
        while (time.monotonic() - t0) < timeout_s:
            flags = self.stage.get_motion_flags()
            if not flags.get("Z"):
                time.sleep(0.06)
                return
            time.sleep(0.06)
