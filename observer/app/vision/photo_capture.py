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
from app.vision.autonomy import AutonomyController, compute_focus_metrics
from app.vision.stitcher import compute_vollath_f4_bio

DEFAULT_PHOTOS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "photos"
VALID_PHOTO_LOOKS = ("raw", "brightfield", "darkfield", "dic", "rheinberg")
_SAFE_PHOTO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")


def _score_photo_frame(
    bgr: np.ndarray,
    objective: str = "10x",
    roi_norm: Optional[tuple[float, float, float, float]] = None,
) -> tuple[float, float, float]:
    """Score a candidate Z-dive burst frame -> (combined_score, vollath_f4, focus_metric)."""
    ih, iw = bgr.shape[:2]
    crop = bgr
    if roi_norm is not None and len(roi_norm) == 4:
        x0 = max(0, min(iw - 32, int(round(float(roi_norm[0]) * iw))))
        y0 = max(0, min(ih - 32, int(round(float(roi_norm[1]) * ih))))
        x1 = max(x0 + 32, min(iw, int(round(float(roi_norm[2]) * iw))))
        y1 = max(y0 + 32, min(ih, int(round(float(roi_norm[3]) * ih))))
        crop = bgr[y0:y1, x0:x1]
    vf4 = compute_vollath_f4_bio(crop)
    f_sc, _t4, _bg = compute_focus_metrics(crop, objective=objective)
    comb = float(f_sc) * (1.0 + 0.70 * min(8.0, vf4))
    return comb, float(vf4), float(f_sc)


def fuse_motion_gated_edf(
    frames_bgr: list[np.ndarray],
    z_degs: list[float],
    objective: str = "10x",
    roi_norm: Optional[tuple[float, float, float, float]] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Select the sharpest Lucky-Focus frame AND synthesize a Motion-Gated EDF all-focus image.

    Returns (best_frame_bgr, edf_frame_bgr, metrics).
    """
    if not frames_bgr:
        raise ValueError("No frames supplied for Z-Dive photo fusion.")
    n_frames = len(frames_bgr)
    if len(z_degs) != n_frames:
        z_degs = [0.0] * n_frames

    scores = [_score_photo_frame(im, objective=objective, roi_norm=roi_norm) for im in frames_bgr]
    best_idx = max(range(n_frames), key=lambda i: scores[i][0])
    best_frame = frames_bgr[best_idx].copy()
    best_comb, best_vf4, best_fsc = scores[best_idx]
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
        }
        return best_frame, best_frame.copy(), metrics

    # Select up to 11 well-spaced slices (always including the exact Lucky-Focus best frame)
    # so fusion stays crisp & fast (<0.5s at 1080p) without redundant micro-step noise.
    if n_frames > 11:
        pick_idx = sorted(set(np.linspace(0, n_frames - 1, 11).round().astype(int).tolist() + [best_idx]))
    else:
        pick_idx = list(range(n_frames))
    sub_frames = [frames_bgr[i] for i in pick_idx]
    best_sub_pos = pick_idx.index(best_idx)

    # Compute per-slice local Laplacian sharpness energy AND detect fast-moving swimmer regions.
    # For static multi-depth structures, local focus changes smoothly across neighboring Z slices,
    # whereas a fast swimmer leaves a localized high-contrast transient blob in only 1-2 slices!
    energies: list[np.ndarray] = []
    grays_blur: list[np.ndarray] = []
    for im in sub_frames:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g_sm = cv2.GaussianBlur(g, (3, 3), 0)
        lap = cv2.Laplacian(g_sm, cv2.CV_32F, ksize=3)
        en = cv2.GaussianBlur(lap * lap, (15, 15), 0) + 1e-3
        energies.append(en)
        grays_blur.append(cv2.GaussianBlur(g, (7, 7), 0))

    # Motion-gate heuristic: pixels whose max-minus-median across the Z burst is large AND peaks
    # far away from the temporal median (fast transient swimmer passing through!) lock cleanly to
    # the single sharpest Lucky-Focus frame so fast swimmers never ghost!
    g_stack = np.stack(grays_blur, axis=0)
    g_med = np.median(g_stack, axis=0)
    # Local brightness jump above the static scene median
    transient_dev = np.max(np.abs(g_stack - g_med[None, :, :]), axis=0)
    # Distinguish transient lateral motion from Z-focus sharpening: static objects grow smoothly
    # across >=3 adjacent slices; fast swimmers occupy each pixel for <=2 slices (low 75th percentile!).
    g_p75 = np.percentile(np.abs(g_stack - g_med[None, :, :]), 75, axis=0)
    motion_raw = ((transient_dev >= 22.0) & (g_p75 < transient_dev * 0.42)).astype(np.float32)
    motion_mask = cv2.GaussianBlur(
        cv2.dilate(motion_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))),
        (15, 15),
        0,
    )
    motion_mask = np.clip(motion_mask, 0.0, 1.0)
    motion_gated_pct = float(np.mean(motion_mask > 0.35) * 100.0)

    en_stack = np.stack(energies, axis=0)
    en_max = np.max(en_stack, axis=0, keepdims=True)
    # Only fuse slices genuinely near the local sharpest depth plane (zeroes out blurry flanks!)
    rel_en = en_stack / np.maximum(en_max, 1e-6)
    rel_gated = np.where(rel_en >= 0.35, rel_en, 0.0)
    w_stack = np.power(rel_gated, 4.0)
    w_sum = np.sum(w_stack, axis=0, keepdims=True)
    # Fallback cleanly to sharpest slice if all gated weights are tiny
    w_norm = np.where(w_sum > 1e-6, w_stack / np.maximum(w_sum, 1e-6), (en_stack >= en_max * 0.999).astype(np.float32))
    w_norm = w_norm / np.maximum(np.sum(w_norm, axis=0, keepdims=True), 1e-6)
    # Equalize per-slice background median to the best frame so Z-dependent condenser
    # stray-light drift never creates dark/bright patch halos around EDF depth seams!
    best_med_bgr = np.median(best_frame[::8, ::8].reshape(-1, 3), axis=0).astype(np.float32)
    acc = np.zeros_like(best_frame, dtype=np.float32)
    for k, im in enumerate(sub_frames):
        im_f = im.astype(np.float32)
        s_med = np.median(im[::8, ::8].reshape(-1, 3), axis=0).astype(np.float32)
        im_f = np.clip(im_f + np.clip(best_med_bgr - s_med, -12.0, 12.0)[None, None, :], 0.0, 255.0)
        acc += im_f * w_norm[k, :, :, None]

    # Blend Motion-Gated regions smoothly back to the crisp single Lucky-Focus frame
    best_f = best_frame.astype(np.float32)
    fused_f = acc * (1.0 - motion_mask[:, :, None]) + best_f * motion_mask[:, :, None]
    edf_frame = np.clip(fused_f, 0.0, 255.0).astype(np.uint8)

    # Measure multi-depth sharpness gain of EDF over the single sharpest frame!
    _ec, edf_vf4, _ef = _score_photo_frame(edf_frame, objective=objective, roi_norm=None)
    _bc, single_vf4, _bf = _score_photo_frame(best_frame, objective=objective, roi_norm=None)
    edf_gain_pct = ((edf_vf4 - single_vf4) / max(0.05, single_vf4)) * 100.0 if single_vf4 > 0.01 else 0.0

    # Count how many distinct slices contributed >=8% of image area as dominant sharp plane
    dom_slice = np.argmax(w_norm, axis=0)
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

        req_look = (look or "").strip().lower()
        if not req_look:
            meta = self.get_photo_meta(photo_id) or {}
            req_look = str(meta.get("default_look") or "darkfield").lower()
        if req_look not in VALID_PHOTO_LOOKS:
            req_look = "raw"
        if req_look == "raw":
            return raw_src

        styled_path = d / f"photo_{v_key}_{req_look}.jpg"
        if styled_path.exists():
            return styled_path

        with self._render_lock:
            if styled_path.exists():
                return styled_path
            raw_bgr = cv2.imread(str(raw_src))
            if raw_bgr is None:
                return None
            styled = AutonomyController._enhance_frame_bgr(raw_bgr, clip_limit=1.70, look_mode=req_look)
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
                    st_im = AutonomyController._enhance_frame_bgr(raw_im, clip_limit=1.70, look_mode=default_look)
                    cv2.imwrite(str(pdir / f"photo_{v_key}_{default_look}.jpg"), st_im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            h_im, w_im = best_raw.shape[:2]
            meta = {
                "id": photo_id,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "objective": obj_name,
                "default_look": default_look,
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
