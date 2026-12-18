"""Unit tests for AutoScope's upgraded microscope photo detector, EDF fusion, multi-frame SR & gallery serving."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.vision.photo_capture import (
    DEFAULT_PHOTOS_DIR,
    PhotoCapturer,
    _score_photo_frame,
    fuse_motion_gated_edf,
)
from app.vision.photo_enhance import (
    compose_gallery_still,
    is_already_darkfield,
    render_photo_look,
    score_biological_frame,
    super_resolve_burst,
    upscale_clean_photo,
)


def _make_synthetic_colony(h: int = 360, w: int = 640, cx: float = 320.0, cy: float = 180.0) -> np.ndarray:
    """Create a realistic darkfield multi-cell emerald Gonium-like colony with crisp internal detail."""
    img = np.full((h, w, 3), 4, dtype=np.uint8)
    offsets = [
        (-28, -24), (0, -28), (28, -24),
        (-30, 0), (-10, -4), (12, 4), (30, 0),
        (-24, 24), (2, 26), (26, 22),
    ]
    for dx, dy in offsets:
        px = int(round(cx + dx))
        py = int(round(cy + dy))
        cv2.circle(img, (px, py), 10, (24, 138, 62), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (px, py), 10, (55, 195, 110), 1, lineType=cv2.LINE_AA)
        # Bright internal pyrenoid dot (non-saturated, < 220)
        cv2.circle(img, (px - 2, py - 2), 3, (115, 212, 145), -1, lineType=cv2.LINE_AA)
    return img


class TestPhotoPipeline(unittest.TestCase):
    def test_score_photo_frame_prefers_sharp_biology_over_glare_noise_and_blur(self) -> None:
        """Upgraded _score_photo_frame must beat blurred, blown-out specular glare, and uniform shot-noise frames."""
        rng = np.random.default_rng(42)

        # 1) Clean sharp emerald colony (well exposed, zero clipping)
        sharp_bio = _make_synthetic_colony()

        # 2) Out-of-focus blurry version of the same colony
        blur_bio = cv2.GaussianBlur(sharp_bio, (15, 15), 4.2)

        # 3) Blown-out saturated specular glare blob (clipped 255 white circle)
        glare_frame = np.full((360, 640, 3), 6, dtype=np.uint8)
        cv2.circle(glare_frame, (320, 180), 42, (255, 255, 255), -1)
        cv2.circle(glare_frame, (320, 180), 50, (252, 252, 252), 4)

        # 4) Pure high-ISO darkfield shot noise / frosted glass grain (no organism)
        noise_frame = np.clip(rng.normal(24.0, 18.0, size=(360, 640, 3)), 0, 255).astype(np.uint8)

        s_sharp, vf_sharp, f_sharp = _score_photo_frame(sharp_bio, objective="10x")
        s_blur, _vf_b, _f_b = _score_photo_frame(blur_bio, objective="10x")
        s_glare, _vf_g, _f_g = _score_photo_frame(glare_frame, objective="10x")
        s_noise, _vf_n, _f_n = _score_photo_frame(noise_frame, objective="10x")

        self.assertGreater(s_sharp, s_blur * 3.0, f"Sharp biology ({s_sharp:.1f}) must easily beat blur ({s_blur:.1f})")
        self.assertGreater(s_sharp, s_glare * 2.0, f"Sharp biology ({s_sharp:.1f}) must beat blown-out glare ({s_glare:.1f})")
        self.assertGreater(s_sharp, s_noise * 5.0, f"Sharp biology ({s_sharp:.1f}) must crush uniform shot noise ({s_noise:.1f})")
        self.assertGreater(vf_sharp, 0.5)
        self.assertGreater(f_sharp, 10.0)

        # Verify auto-subject detection locks tightly onto the colony when roi_norm=None
        info = score_biological_frame(sharp_bio, objective="10x", roi_norm=None)
        self.assertIsNotNone(info["subject_bbox"])
        bx, by, bw, bh = info["subject_bbox"]
        self.assertAlmostEqual(bx + bw * 0.5, 320.0, delta=25.0)
        self.assertAlmostEqual(by + bh * 0.5, 180.0, delta=25.0)
        self.assertLess(info["fg_sat_frac"], 0.02)

    def test_fuse_motion_gated_edf_aligns_lateral_stage_wobble(self) -> None:
        """Z-dive EDF must compensate sub-pixel/multi-pixel XY stage wobble instead of creating double-edge blur."""
        z_degs = [-6.0, -3.0, 0.0, 3.0, 6.0]
        base_l = np.full((240, 420, 3), 26, dtype=np.uint8)
        for dx, dy in ((-14, -8), (0, 0), (14, 8), (-8, 12), (10, -10)):
            cv2.circle(base_l, (110 + dx, 120 + dy), 5, (48, 185, 95), -1, lineType=cv2.LINE_AA)
        base_r = np.full((240, 420, 3), 26, dtype=np.uint8)
        for dx, dy in ((-12, -10), (2, 4), (16, -6), (-6, 12), (8, 10)):
            cv2.circle(base_r, (310 + dx, 120 + dy), 5, (75, 195, 165), -1, lineType=cv2.LINE_AA)

        # Introduce realistic 2.5 px lateral Z-shaft wobble across Z slices
        frames = []
        for idx, zv in enumerate(z_degs):
            sig_l = max(0.01, abs(zv - (-3.0)) * 0.8)
            sig_r = max(0.01, abs(zv - 3.0) * 0.8)
            li = cv2.GaussianBlur(base_l, (0, 0), sig_l) if sig_l > 0.4 else base_l.copy()
            ri = cv2.GaussianBlur(base_r, (0, 0), sig_r) if sig_r > 0.4 else base_r.copy()
            frm = np.clip(li.astype(np.int16) + ri.astype(np.int16) - 26, 0, 255).astype(np.uint8)
            shift_x = (idx - 2) * 1.4
            shift_y = (idx - 2) * 0.8
            M = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
            frames.append(cv2.warpAffine(frm, M, (420, 240), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))

        best_raw, edf_raw, metrics = fuse_motion_gated_edf(frames, z_degs, objective="10x")
        self.assertEqual(best_raw.shape, (240, 420, 3))
        self.assertEqual(edf_raw.shape, (240, 420, 3))
        self.assertGreater(metrics["aligned_max_shift_px"], 0.8, "Z-dive XY alignment did not detect wobble shift!")

        # Both left and right clusters must stay crisp in aligned EDF (zero wobble ghost blur)
        lap_l = float(np.var(cv2.Laplacian(cv2.cvtColor(edf_raw[75:165, 65:155], cv2.COLOR_BGR2GRAY), cv2.CV_32F)))
        lap_r = float(np.var(cv2.Laplacian(cv2.cvtColor(edf_raw[75:165, 265:355], cv2.COLOR_BGR2GRAY), cv2.CV_32F)))
        self.assertGreater(lap_l, 90.0, f"Aligned EDF left cluster soft: {lap_l:.1f}")
        self.assertGreater(lap_r, 90.0, f"Aligned EDF right cluster soft: {lap_r:.1f}")

    def test_super_resolve_burst_improves_snr_sharpness_and_outputs_1080p_without_ringing(self) -> None:
        """Multi-frame sub-pixel SR must boost SNR & crispness, gate out moving distractors, and compose >=1920x1080."""
        rng = np.random.default_rng(123)
        # Render ground truth at 2x resolution, then downsample with known sub-pixel shifts + sensor noise
        gt = _make_synthetic_colony(h=720, w=1280, cx=640.0, cy=360.0)
        shifts = [
            (-1.6, -0.9), (-1.1, -0.4), (-0.6, -0.2), (-0.25, 0.15),
            (0.0, 0.0),
            (0.35, 0.20), (0.80, 0.45), (1.35, 0.70), (1.85, 1.05),
        ]
        frames = []
        for k, (sx, sy) in enumerate(shifts):
            M = np.array([[1.0, 0.0, sx * 2.0], [0.0, 1.0, sy * 2.0]], dtype=np.float32)
            shifted_gt = cv2.warpAffine(gt, M, (1280, 720), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            lr = cv2.resize(cv2.GaussianBlur(shifted_gt, (3, 3), 0.7), (640, 360), interpolation=cv2.INTER_AREA)
            # Add realistic darkfield CMOS shot noise
            noise = rng.normal(0.0, 5.5, size=lr.shape)
            noisy = np.clip(lr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
            # Fast independent distractor ONLY in frame k=2 (must NOT ghost into SR output!)
            if k == 2:
                cv2.circle(noisy, (230, 180), 9, (215, 220, 200), -1)
            frames.append(noisy)

        peak_idx = 4
        bbox = (280, 140, 80, 80)
        sr_roi, sb_sr, metrics = super_resolve_burst(
            frames,
            peak_idx=peak_idx,
            subject_bbox=bbox,
            scale=2.5,
            max_neighbors=8,
            is_darkfield=True,
        )

        self.assertGreaterEqual(metrics["frames_fused"], 5, f"Expected >=5 fused frames, got {metrics['frames_fused']}")
        self.assertGreater(metrics["snr_gain_x"], 1.35, f"Expected measurable SNR boost >1.35x, got {metrics['snr_gain_x']}")
        self.assertGreater(
            metrics["subject_sharp_after"],
            metrics["subject_sharp_before"] * 0.95,
            f"SR blurred subject: {metrics['subject_sharp_before']} -> {metrics['subject_sharp_after']}",
        )
        # Verify zero extreme highlight ringing / blowout (synthetic colony max is ~212, never 255 ring!)
        self.assertLessEqual(int(np.max(sr_roi)), 248, "Excessive ringing/clipping detected in SR output!")

        # Compose onto uniform 1920x1080 gallery canvas
        out_1080 = compose_gallery_still(
            sr_roi,
            sb_sr,
            out_size=(1920, 1080),
            target_height_frac=0.36,
            max_total_upscale=4.5,
            native_scale_already=2.5,
            is_darkfield=True,
        )
        self.assertEqual(out_1080.shape, (1080, 1920, 3))

        # Verify upscale_clean_photo also enforces >= 1920x1080 cleanly
        up_small = upscale_clean_photo(frames[peak_idx], min_width=1920, min_height=1080, is_darkfield=True)
        self.assertGreaterEqual(up_small.shape[1], 1920)
        self.assertGreaterEqual(up_small.shape[0], 1080)

    def test_darkfield_native_look_rendering_never_double_darkfields_or_explodes(self) -> None:
        """Darkfield-native stills must stay clean across darkfield/raw/dic/rheinberg without noise explosion."""
        df_colony = _make_synthetic_colony(h=360, w=640)
        self.assertTrue(is_already_darkfield(df_colony))

        # Darkfield on already-darkfield returns identical clean image (zero double-darkfield crushing!)
        df_same = render_photo_look(df_colony, "darkfield", source_is_darkfield=True)
        self.assertTrue(np.array_equal(df_colony, df_same))

        # DIC 3D on already-darkfield must have clean slate backdrop (~35..65), zero 255 blowout explosion!
        dic_img = render_photo_look(df_colony, "dic", source_is_darkfield=True)
        self.assertEqual(dic_img.shape, df_colony.shape)
        dic_g = cv2.cvtColor(dic_img, cv2.COLOR_BGR2GRAY)
        self.assertLess(float(np.mean(dic_g >= 248)), 0.01, "DIC look blew out darkfield photo!")
        self.assertGreater(float(np.median(dic_g)), 25.0)
        self.assertLess(float(np.median(dic_g)), 80.0)

        # Rheinberg on already-darkfield must produce deep royal sapphire water (B > G > R in background)
        rh_img = render_photo_look(df_colony, "rheinberg", source_is_darkfield=True)
        bg_patch = rh_img[10:40, 10:40]
        self.assertGreater(float(np.mean(bg_patch[:, :, 0])), float(np.mean(bg_patch[:, :, 2])) + 20.0)

        # PhotoCapturer must honor source_mode="darkfield_rendered" without double-darkfielding
        with tempfile.TemporaryDirectory() as tmp:
            pc = PhotoCapturer(camera=None, stage=None, autonomy=None, photos_dir=Path(tmp))
            pid = "photo_df_native_test"
            pdir = Path(tmp) / pid
            pdir.mkdir(parents=True)
            cv2.imwrite(str(pdir / "photo_edf_raw.jpg"), df_colony)
            cv2.imwrite(str(pdir / "photo_best_raw.jpg"), df_colony)
            (pdir / "meta.json").write_text(
                json.dumps({"id": pid, "default_look": "darkfield", "source_mode": "darkfield_rendered"}),
                encoding="utf-8",
            )
            p_df = pc.get_photo_image_path(pid, variant="edf", look="darkfield")
            self.assertEqual(p_df, pdir / "photo_edf_raw.jpg")
            for lk in ("dic", "rheinberg", "raw"):
                p_lk = pc.get_photo_image_path(pid, variant="edf", look=lk)
                self.assertIsNotNone(p_lk)
                self.assertTrue(p_lk.exists())

    def test_curated_gallery_photos_all_high_res_and_servable(self) -> None:
        """Every curated photo in observer/data/photos must be uniform >=1920x1080 and cleanly served."""
        pc = PhotoCapturer(camera=None, stage=None, autonomy=None, photos_dir=DEFAULT_PHOTOS_DIR)
        photos = pc.list_photos(limit=60)
        self.assertGreaterEqual(len(photos), 6, "Expected at least 6 curated gallery photos")

        for meta in photos:
            pid = meta["id"]
            self.assertGreaterEqual(int(meta.get("width_px", 0)), 1920, f"{pid} width < 1920")
            self.assertGreaterEqual(int(meta.get("height_px", 0)), 1080, f"{pid} height < 1080")
            for variant in ("edf", "best"):
                p_img = pc.get_photo_image_path(pid, variant=variant)
                self.assertIsNotNone(p_img, f"{pid} missing {variant}")
                self.assertTrue(p_img.exists(), f"{pid} {variant} path does not exist")
                im = cv2.imread(str(p_img))
                self.assertIsNotNone(im, f"{pid} {variant} unreadable")
                self.assertGreaterEqual(im.shape[1], 1920, f"{pid} {variant} actual width < 1920")
                self.assertGreaterEqual(im.shape[0], 1080, f"{pid} {variant} actual height < 1080")

    def test_edge_subject_sr_still_has_zero_black_letterbox_bars(self) -> None:
        from app.vision.photo_enhance import compose_gallery_still, super_resolve_burst

        # Synthesize a textured 960x540 burst with a bright organism right near the left edge (x=80)
        rng = np.random.default_rng(42)
        base = rng.integers(32, 46, size=(540, 960, 3), dtype=np.uint8)
        frames = []
        for k in range(5):
            fr = base.copy()
            cv2.circle(fr, (95 + k, 260), 28, (90, 210, 120), -1)
            cv2.circle(fr, (95 + k, 260), 12, (200, 255, 210), -1)
            frames.append(fr)

        min_h = 1080.0 / 2.55
        min_w = min_h * (1920.0 / 1080.0)
        sr_roi, sb_sr, _m = super_resolve_burst(
            frames,
            peak_idx=2,
            subject_bbox=(65, 230, 62, 62),
            scale=2.5,
            max_neighbors=4,
            roi_pad_mult=2.5,
            is_darkfield=True,
            min_roi_size=(int(np.ceil(min_w)) + 4, int(np.ceil(min_h)) + 4),
        )
        out = compose_gallery_still(
            sr_roi,
            sb_sr,
            out_size=(1920, 1080),
            target_height_frac=0.30,
            max_total_upscale=2.55,
            native_scale_already=2.5,
            is_darkfield=True,
        )
        self.assertEqual(out.shape, (1080, 1920, 3))
        # Left 10% columns MUST contain real textured optical pixels (matching right edge), NEVER a solid-0 black bar!
        left_strip_mean = float(np.mean(out[:, :192]))
        right_strip_mean = float(np.mean(out[:, -192:]))
        self.assertGreater(left_strip_mean, 15.0, f"Synthetic black left bar detected (left mean={left_strip_mean:.2f})!")
        self.assertGreater(right_strip_mean, 15.0, f"Synthetic black right bar detected (right mean={right_strip_mean:.2f})!")
        self.assertLess(abs(left_strip_mean - right_strip_mean), 10.0, "Left edge bar mismatch vs right edge!")


if __name__ == "__main__":
    unittest.main()
