"""Custom-viewMatrix Onshape renderer + Photo-vs-CAD side-by-side & silhouette overlay generator for Microscope v2."""

from __future__ import annotations

import asyncio
import base64
import io
import math
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from dotenv import load_dotenv
from PIL import Image
from scipy.ndimage import rotate

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials

import scripts.cad_helpers as H

USER_UPLOAD_DIR = Path(
    r"C:\Users\Fish\.gemini\antigravity\brain\aaf6b3eb-5667-4140-a58d-b3f01c8fc161\.user_uploaded"
)
PHOTO_1_HEAD = USER_UPLOAD_DIR / "media_1795641812534_cf4c9859.jpg"
PHOTO_2_RR34 = USER_UPLOAD_DIR / "media_1795641812563_5d30fa59.jpg"
PHOTO_3_LR34 = USER_UPLOAD_DIR / "media_1795641812587_a6bf96f7.jpg"
PHOTO_4_REAR = USER_UPLOAD_DIR / "media_1795641812610_85fadfda.jpg"
PHOTO_FLASH_KNOBS = USER_UPLOAD_DIR / "media_1795643045825_9e1596f7.jpg"


def make_view_matrix(azim_deg: float, elev_deg: float) -> str:
    """Build Onshape 12-float 3x4 viewMatrix string from camera direction (azimuth, elevation).

    Coordinate convention (matching Microscope CAD):
      +X = Right, -Y = Front (toward viewer in Front view), +Y = Rear, +Z = Up.
      azim_deg =   0 -> looking from -Y toward +Y (Front view)
      azim_deg =  90 -> looking from +X toward -X (Right side view)
      azim_deg = 180 -> looking from +Y toward -Y (Rear view)
      azim_deg = -90 -> looking from -X toward +X (Left side view)
      elev_deg >   0 -> camera above horizon looking down toward origin.
    """
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    eye = np.array(
        [
            math.sin(az) * math.cos(el),
            -math.cos(az) * math.cos(el),
            math.sin(el),
        ],
        dtype=float,
    )
    eye /= np.linalg.norm(eye)

    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(eye, world_up)) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0])

    right = np.cross(world_up, eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    up /= np.linalg.norm(up)

    vals = [
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        eye[0], eye[1], eye[2], 0.0,
    ]
    return ",".join(f"{v:.6f}" for v in vals)


async def render_element_view(
    client: OnshapeClient,
    kind: str,
    elem_id: str,
    view_matrix: str,
    *,
    width: int = 1000,
    height: int = 1200,
    edges: bool = True,
) -> Image.Image:
    ep = "assemblies" if kind == "assembly" else "partstudios"
    path = f"/api/v9/{ep}/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/shadedviews"
    resp = await client.get(
        path,
        params={
            "viewMatrix": view_matrix,
            "outputWidth": width,
            "outputHeight": height,
            "pixelSize": 0.0,
            "edges": "true" if edges else "false",
            "useAntiAliasing": "true",
        },
    )
    png_bytes = base64.b64decode(resp["images"][0])
    return Image.open(io.BytesIO(png_bytes)).convert("RGBA")


def crop_to_content(img: Image.Image, pad_frac: float = 0.04) -> Image.Image:
    """Trim uniform white/transparent border around an Onshape shaded render."""
    arr = np.asarray(img)
    if arr.shape[2] == 4:
        mask = (arr[:, :, 3] > 10) & ~((arr[:, :, 0] > 250) & (arr[:, :, 1] > 250) & (arr[:, :, 2] > 250))
    else:
        mask = ~((arr[:, :, 0] > 250) & (arr[:, :, 1] > 250) & (arr[:, :, 2] > 250))
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return img
    h, w = arr.shape[:2]
    pad_x = int((xs.max() - xs.min()) * pad_frac)
    pad_y = int((ys.max() - ys.min()) * pad_frac)
    x0, x1 = max(0, xs.min() - pad_x), min(w, xs.max() + pad_x)
    y0, y1 = max(0, ys.min() - pad_y), min(h, ys.max() + pad_y)
    return img.crop((x0, y0, x1, y1))


def crop_relative(img: Image.Image, box_frac: Tuple[float, float, float, float]) -> Image.Image:
    """Crop a fractional (x0, y0, x1, y1) sub-window out of a tightly-cropped CAD render."""
    tight = crop_to_content(img, pad_frac=0.01)
    w, h = tight.size
    x0 = max(0, int(w * box_frac[0]))
    y0 = max(0, int(h * box_frac[1]))
    x1 = min(w, int(w * box_frac[2]))
    y1 = min(h, int(h * box_frac[3]))
    return tight.crop((x0, y0, x1, y1))


def make_comparison_panel(
    photo_img: Image.Image,
    cad_img: Image.Image,
    title: str,
    out_path: Path,
    *,
    overlay_alpha: float = 0.45,
    skip_tight_crop: bool = False,
) -> None:
    """Save a 3-panel comparison: [Real Photo | CAD Render (Matched View) | Translucent Overlay]."""
    import matplotlib.pyplot as plt

    cad_tight = cad_img if skip_tight_crop else crop_to_content(cad_img, pad_frac=0.02)
    pw, ph = photo_img.size
    cw, ch = cad_tight.size
    scale = min((pw * 0.96) / cw, (ph * 0.94) / ch)
    new_w, new_h = max(1, int(cw * scale)), max(1, int(ch * scale))
    cad_resized = cad_tight.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (pw, ph), (255, 255, 255, 255))
    ox = (pw - new_w) // 2
    oy = (ph - new_h) // 2
    canvas.paste(cad_resized, (ox, oy), cad_resized)

    p_arr = np.asarray(photo_img.convert("RGB"), dtype=np.float32)
    c_arr = np.asarray(canvas.convert("RGB"), dtype=np.float32)
    is_cad = ~((c_arr[:, :, 0] > 248) & (c_arr[:, :, 1] > 248) & (c_arr[:, :, 2] > 248))
    blend = p_arr.copy()
    blend[is_cad] = (1.0 - overlay_alpha) * p_arr[is_cad] + overlay_alpha * (
        0.75 * c_arr[is_cad] + 0.25 * np.array([0.0, 220.0, 255.0])
    )
    overlay_img = Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))

    fig, axes = plt.subplots(1, 3, figsize=(18, 8), dpi=150)
    axes[0].imshow(photo_img)
    axes[0].set_title("Real Photo")
    axes[0].axis("off")

    axes[1].imshow(canvas.convert("RGB"))
    axes[1].set_title("Onshape CAD v2 (Matched View & Colors)")
    axes[1].axis("off")

    axes[2].imshow(overlay_img)
    axes[2].set_title("Silhouette & Geometry Overlay")
    axes[2].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


async def render_all_verification_views(
    out_dir: Path,
    tag: str = "pass2",
    *,
    include_knobs_studio: bool = True,
) -> Dict[str, Path]:
    """Render Microscope Assembly v2 + Stage v2 (+ optional Knobs v2) in one lean batch per verification round."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tabs = H.load_v2_tabs()
    asm_id = tabs["asm_v2"]
    ps_stage = tabs["ps_stage"]
    ps_knobs = tabs["ps_knobs"]

    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    saved: Dict[str, Path] = {}
    async with OnshapeClient(creds) as client:
        # 1. Right Side View (matches leveled IMG_0355)
        im355_raw = np.rot90(np.asarray(Image.open(r"c:\Code\Microscope\scans\IMG_0355.jpg")), 2)
        im355 = Image.fromarray(rotate(im355_raw, angle=5.07, reshape=False, order=1)[480:2430, 420:1720])
        cad_right = await render_element_view(client, "assembly", asm_id, make_view_matrix(90.0, 0.0), width=950, height=1300)
        p_side = out_dir / f"{tag}_cmp_side.png"
        make_comparison_panel(im355, cad_right, f"{tag.upper()} — Side Profile (IMG_0355 vs Right View)", p_side)
        saved["side"] = p_side

        # 2. Front View (matches IMG_0356)
        im356 = Image.fromarray(np.rot90(np.asarray(Image.open(r"c:\Code\Microscope\scans\IMG_0356.jpg")), 1)[330:2450, 680:1610])
        cad_front = await render_element_view(client, "assembly", asm_id, make_view_matrix(0.0, 0.0), width=850, height=1300)
        p_front = out_dir / f"{tag}_cmp_front.png"
        make_comparison_panel(im356, cad_front, f"{tag.upper()} — Front View (IMG_0356 vs Front View)", p_front)
        saved["front"] = p_front

        # 3. Rear View (matches Photo 4 — elevated ~16 deg from rear)
        p4 = Image.open(PHOTO_4_REAR).crop((140, 0, 620, 920))
        cad_rear = await render_element_view(client, "assembly", asm_id, make_view_matrix(180.0, 16.0), width=800, height=1300)
        p_rear = out_dir / f"{tag}_cmp_rear.png"
        make_comparison_panel(p4, cad_rear, f"{tag.upper()} — Rear View (Photo 4 vs Az=180°, El=16°)", p_rear)
        saved["rear"] = p_rear

        # 4. Right-Rear 3/4 View (matches Photo 2 — azim 128°, elev 22°)
        p2 = Image.open(PHOTO_2_RR34).crop((30, 0, 660, 960))
        cad_rr34 = await render_element_view(client, "assembly", asm_id, make_view_matrix(128.0, 22.0), width=900, height=1300)
        p_rr34 = out_dir / f"{tag}_cmp_right_rear_34.png"
        make_comparison_panel(p2, cad_rr34, f"{tag.upper()} — Right-Rear 3/4 (Photo 2 vs Az=128°, El=22°)", p_rr34)
        saved["right_rear_34"] = p_rr34

        # 5. Left-Rear 3/4 View (matches Photo 3 — azim -130°, elev 22°)
        p3 = Image.open(PHOTO_3_LR34).crop((80, 0, 720, 960))
        cad_lr34 = await render_element_view(client, "assembly", asm_id, make_view_matrix(-130.0, 22.0), width=900, height=1300)
        p_lr34 = out_dir / f"{tag}_cmp_left_rear_34.png"
        make_comparison_panel(p3, cad_lr34, f"{tag.upper()} — Left-Rear 3/4 (Photo 3 vs Az=-130°, El=22°)", p_lr34)
        saved["left_rear_34"] = p_lr34

        # 6. Stage Underside View (matches IMG_0357 upright orientation: -Y front at top, +X 3-bay rib box on right)
        im357 = Image.open(r"c:\Code\Microscope\scans\analysis\crop_357_underside.jpg")
        cad_stage_bot = await render_element_view(client, "partstudio", ps_stage, make_view_matrix(-12.0, -64.0), width=1000, height=1100)
        p_stage = out_dir / f"{tag}_cmp_stage_underside.png"
        make_comparison_panel(im357, cad_stage_bot, f"{tag.upper()} — Stage Underside (IMG_0357 vs Az=-12°, El=-64°)", p_stage, overlay_alpha=0.35)
        saved["stage_underside"] = p_stage

        # 7. Head, Dome, Objectives & Slide Clip Close-Up (matches Photo 1 — Left-Front 3/4, Az=-78°, El=16°)
        p1 = Image.open(PHOTO_1_HEAD)
        cad_head_full = await render_element_view(client, "assembly", asm_id, make_view_matrix(-78.0, 16.0), width=1400, height=1600)
        cad_head_crop = crop_relative(cad_head_full, (0.0, 0.14, 0.94, 0.72))
        p_head = out_dir / f"{tag}_cmp_head.png"
        make_comparison_panel(p1, cad_head_crop, f"{tag.upper()} — Head/Dome/Objectives/Clip Close-Up (Photo 1 vs Az=-78°, El=16°)", p_head, overlay_alpha=0.35, skip_tight_crop=True)
        saved["head"] = p_head

        # 8. Front-Right 3/4 Hero Iso + Flash Knobs/Bellows/Switch Close-Up (1 single high-res render!)
        p_flash = Image.open(PHOTO_FLASH_KNOBS)
        cad_iso = await render_element_view(client, "assembly", asm_id, make_view_matrix(48.0, 14.0), width=1400, height=1600)
        cad_flash_crop = crop_relative(cad_iso, (0.30, 0.56, 0.99, 0.92))
        p_flash_cmp = out_dir / f"{tag}_cmp_flash_knobs.png"
        make_comparison_panel(p_flash, cad_flash_crop, f"{tag.upper()} — Flash Close-Up: Bellows, XY Knobs, Focus Knobs, Switch (Az=48°, El=14°)", p_flash_cmp, overlay_alpha=0.32, skip_tight_crop=True)
        saved["flash_knobs"] = p_flash_cmp

        # Save clean standalone colored renders (zero extra API calls!)
        cad_iso.save(out_dir / f"{tag}_iso_front_right.png")
        cad_rr34.save(out_dir / f"{tag}_iso_rear_right.png")
        cad_right.save(out_dir / f"{tag}_ortho_right.png")
        cad_front.save(out_dir / f"{tag}_ortho_front.png")
        cad_stage_bot.save(out_dir / f"{tag}_stage_underside_34.png")

        if include_knobs_studio:
            cad_knobs = await render_element_view(client, "partstudio", ps_knobs, make_view_matrix(36.0, 20.0), width=1000, height=700)
            p_knobs = out_dir / f"{tag}_knobs_iso.png"
            cad_knobs.save(p_knobs)
            saved["knobs_iso"] = p_knobs

    for k, v in saved.items():
        print(f"Saved {k:16s} -> {v}")
    return saved


if __name__ == "__main__":
    import sys

    tag = sys.argv[1] if len(sys.argv) > 1 else "pass2"
    no_knobs = "--no-knobs" in sys.argv
    asyncio.run(
        render_all_verification_views(
            Path(r"c:\Code\Microscope\scans\analysis\verify"),
            tag=tag,
            include_knobs_studio=not no_knobs,
        )
    )
