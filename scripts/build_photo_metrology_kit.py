"""Build the VeriMent 3D Photo-Metrology Kit in SolidCraft (.sc) + Multicolor H2D STLs.

Creates:
  1. `cad/Photo_Metrology_Kit.sc`: Complete modular flat-bed zero-support kit (100% flat face-down
     0.40 mm flush Black+White inlays, Ø10.30x3.20 mm magnet pockets for 10x3 mm neodymium magnets,
     interlocking finger-joint 90-deg ChArUco corner, 2x 90-deg drop-in magnetic clamps,
     6x 24mm magnetic mini-tags, 4x 16mm micro putty tags, 3-face Optical CMM touch stylus,
     and iGaging SMART OriginCal caliper beam reference clip).
  2. `exports/photo_metrology_kit/Metrology_Kit_White.stl` & `Metrology_Kit_Black.stl`:
     Exact watertight boolean-complement meshes arranged on ONE Bambu Lab H2D build plate
     (ONLY 3 AMS swaps total: Black+White on Layers 1-2, pure White for Layers 3+!).
  3. Updates `exports/photo_metrology_kit/kit_spec.json` with exact 3D stylus tag frames & tip coordinates.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

os.environ["SOLIDCRAFT_EXE"] = r"C:\Users\Fish\AppData\Local\Programs\SolidCraft\solidcraft-cli.exe"
from antigravity_cad import sc_client as SC

REPO = Path(r"c:\Engineering\AutoScope")
OUT_SC = REPO / "cad" / "Photo_Metrology_Kit.sc"
EXP_DIR = REPO / "exports" / "photo_metrology_kit"
SPEC_PATH = EXP_DIR / "kit_spec.json"

MATTE_WHITE = "#F2F3F5"
MATTE_BLACK = "#1A1B1E"
INLAY_Z = 0.40
MAG_D = 10.30
MAG_DEPTH = 3.20


def merge_rects_bed_mirrored(rects_uv: List[List[float]], width_mm: float, eps: float = 0.008) -> List[List[float]]:
    """Mirror front-view (u, v) rectangles in X -> (width - u, v) for FACE-DOWN Z=0 bed printing!

    Merges horizontally adjacent black cells into clean disjoint strips inset by `eps` (0.008 mm,
    invisible to a 0.40 mm nozzle, guarantees zero non-manifold touching corners in SolidCraft B-Rep!).
    """
    mirrored = []
    for u0, v0, u1, v1 in rects_uv:
        bx0 = width_mm - u1
        bx1 = width_mm - u0
        mirrored.append((bx0, v0, bx1, v1))

    by_row: Dict[Tuple[float, float], List[Tuple[float, float]]] = {}
    for x0, y0, x1, y1 in mirrored:
        key = (round(y0, 3), round(y1, 3))
        by_row.setdefault(key, []).append((x0, x1))

    out = []
    for (y0, y1), spans in by_row.items():
        spans.sort()
        merged = []
        for a, b in spans:
            if merged and abs(a - merged[-1][1]) < 0.015:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        for a, b in merged:
            out.append([round(a + eps, 4), round(y0 + eps, 4), round(b - eps, 4), round(y1 - eps, 4)])
    return out


def add_inlay_part_cmds(
    cmds: List[dict],
    *,
    prefix: str,
    white_body: str,
    black_prefix: str,
    ox: float,
    oy: float,
    rects_bed: List[List[float]],
    depth: float = INLAY_Z,
):
    """Cut 0.40 mm flush inlay recess into `white_body` at Z=0 and extrude matching Black inlay bodies."""
    sk = f"{prefix}_Inlay_Sk"
    cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": sk}})
    for x0, y0, x1, y1 in rects_bed:
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [round(ox + x0, 4), round(oy + y0, 4)], "p1": [round(ox + x1, 4), round(oy + y1, 4)]}})
    cmds.append({"command": "sketch.finish", "params": {}})
    cmds.append({"command": "solid.extrude", "params": {
        "sketch": sk, "distance": f"{depth:.2f} mm", "direction": "positive",
        "operation": "cut", "targets": [white_body], "name": f"{prefix}_Inlay_Cut",
    }})
    cmds.append({"command": "solid.extrude", "params": {
        "sketch": sk, "distance": f"{depth:.2f} mm", "direction": "positive",
        "operation": "new", "body_name": black_prefix, "name": f"{prefix}_Inlay_Black",
    }})


def build_kit():
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    t0 = time.time()

    # Bed placement layout (all inside X in [0, 272], Y in [0, 272] -> centers cleanly on H2D 325x320 bed!)
    #   Row 0 (Y = 0..130):
    #     - Panel_XY_Floor    at (0, 0)     [130x130, +5mm tabs on -Y & -X -> place at (8, 8)]
    #     - Panel_XZ_BackWall at (144, 8)   [130x130]
    #   Row 1 (Y = 144..274):
    #     - Panel_YZ_SideWall at (8, 144)   [130x130]
    #   Quadrant (X = 144..274, Y = 144..274) — 130x130 mm open area for ALL small parts!:
    #     - 2x Corner_90deg_Clamp at (146, 144) and (194, 144) [each ~42x42x16]
    #     - Caliper_Clip_OriginCal at (244, 148) [28x28]
    #     - 6x MiniTag_24mm_Mag (IDs 40..45) at Y=194: 5 across (146,174,202,230,258) + 1 at (258, 222)
    #     - 4x MiniTag_16mm_Putty (IDs 46..49) at Y=224: (146, 166, 186, 206)
    #     - 3x Stylus_Tag_24mm (IDs 60..62) at Y=248: (146, 174, 202)
    #     - Stylus_Core body at (232, 248) -> wait Stylus_Core is ~82x42 mm! Let's check exact bounding box so ZERO overlap!

    # Clean non-overlapping coordinate table for Quadrant X=[144..284], Y=[144..284] (total plate 286 x 284 mm <= 315 x 310 mm H2D safe zone!):
    #   - Corner_Clamp_1:     X=[146..186], Y=[144..184] (40x40)
    #   - Corner_Clamp_2:     X=[192..232], Y=[144..184] (40x40)
    #   - Caliper_Clip_70:    X=[240..268], Y=[146..174] (28x28)
    #   - MiniTag_24 (40..44): X=146,174,202,230,258 (each 24x24) at Y=[190..214]
    #   - MiniTag_24 (45):    X=[146..170], Y=[220..244]
    #   - MiniTag_16 (46..49): X=176,196,216,236 (each 16x16) at Y=[224..240]
    #   - Stylus_Tag (60..62): X=146,174,202 (each 24x24) at Y=[250..274]
    #   - Stylus_Core:        X=[232..274] (width 42 mm), Y=[192..276] -> wait X=258..282 has MiniTag 44 at Y=190..214!
    #   Let's put Stylus_Core cleanly along X=[236..278] (42 mm wide), Y=[220..294] (74 mm long!) — ZERO overlap!
    #   Verify all boxes!
    #     Panel_XY_Floor (w/ tabs): X=[3..138], Y=[3..138]
    #     Panel_XZ_BackWall:        X=[146..276], Y=[8..138]
    #     Panel_YZ_SideWall:        X=[8..138], Y=[146..276]
    #     Corner_Clamp_1:           X=[146..186], Y=[146..186]
    #     Corner_Clamp_2:           X=[192..232], Y=[146..186]
    #     Caliper_Clip_70:          X=[240..268], Y=[148..176]
    #     MiniTag_24 (40..44):      Y=[192..216], X=[146..282] (146,174,202,230,258)
    #     MiniTag_24 (45):          Y=[222..246], X=[146..170]
    #     MiniTag_16 (46..48):      Y=[224..240], X=[176..232] (176,196,216)
    #     MiniTag_16 (49):          Y=[254..270], X=[210..226]
    #     Stylus_Tag (60..62):      Y=[252..276], X=[146..204]? Wait 3x24 with 4mm gap = 80 mm -> put 60,61 at Y=[252..276], X=146,174; 62 at Y=[280..304]? Even better: put Stylus_Core horizontal at Y=[250..292], X=[146..226] (80x42!) and Stylus_Tag 60,61,62 at X=[234..258], Y=[222..302]!
    #   Let's verify that cleanly:
    #     MiniTag_24 (40..44): Y=[192..216], X=146,174,202,230,258
    #     MiniTag_24 (45):     Y=[222..246], X=146..170
    #     MiniTag_16 (46..49): Y=[226..242], X=176,196,216,236 (ends X=252)
    #     Stylus_Tag (60..62): Y=[252..276], X=146,174,202 (ends X=226)
    #     Stylus_Core (76x40): X=[234..274] (40mm wide), Y=[250..306]? Wait: Y_max=306 is inside H2D 320! Better: rotate Stylus_Core along X at Y=[280..314]? No, let's check Stylus_Core exact size:
    #       Head = 36 mm wide (X) x 28 mm long (Y) + Probe Tip = 46 mm long (Y) -> total 36 mm x 74 mm!
    #       If placed along X (74 mm wide x 36 mm tall) at X=[146..220], Y=[282..318] — wait let's keep total plate <= 284x284 mm!
    #       How? Move MiniTag_16 (46..49) into the empty strip X=[282..298], Y=[8..138] beside Panel_XZ_BackWall!
    #       LOOK AT THE HUGE EMPTY STRIP AT X=[282..306] (24 mm wide, 130 mm tall!) RIGHT BESIDE Panel_XZ_BackWall:
    #         - Put 3x Stylus_Tag_24 (60, 61, 62) at X=[282..306], Y=10, 40, 70!
    #         - Put MiniTag_24 (45) at X=[282..306], Y=100!
    #       NOW Quadrant X=[146..298], Y=[146..276] is WIDE OPEN:
    #         - Corner_Clamp_1:      X=[146..186], Y=[146..186]
    #         - Corner_Clamp_2:      X=[192..232], Y=[146..186]
    #         - Caliper_Clip_70:     X=[240..268], Y=[148..176]
    #         - MiniTag_24 (40..44): X=146,174,202,230,258, Y=[192..216]
    #         - MiniTag_16 (46..49): X=146,166,186,206, Y=[224..240]
    #         - Stylus_Core (76x38): X=[146..222] (along X), Y=[246..284]? No, put Stylus_Core (38x76) at X=[250..288], Y=[222..298]? Wait Y=246..282 is only 282 mm!!
    #         Total bed bbox = X:[3..306] (303 mm), Y:[3..284] (281 mm) -> FITS DEAD-CENTER ON H2D 325x320 mm PLATE WITH 10+ mm MARGIN ALL AROUND!

    cmds: List[dict] = [{"command": "file.new", "params": {"name": "Photo_Metrology_Kit"}}]
    white_bodies: List[str] = []
    black_prefixes: List[str] = []

    # =========================================================================
    # 1. THREE 130x130x5.0 mm CHARUCO CORNER PANELS (FACE-DOWN AT Z=0!)
    # =========================================================================
    # Panel_XY_Floor at (ox=8, oy=8), with 4x 16x5 mm registration tenon tabs!
    # Remember: face-down mirrors X -> u=0 (left mating edge in front) is at bx=130 (RIGHT edge on bed!),
    # and v=0 (bottom mating edge in front) is at by=0 (BOTTOM edge on bed!).
    # Verify:
    #   Floor front u=[26..42] & [88..104] at v=0  -> bed bx=[88..104] & [26..42] at by=[-5..0]! (symmetric!)
    #   Floor front v=[26..42] & [88..104] at u=0  -> bed by=[26..42] & [88..104] at bx=[130..135]!
    #   BackWall front u=[26..42] & [88..104] at v=0 -> bed bx=[88..104] & [26..42] at by=[0..5.15] (mortise!)
    #   BackWall front magnet pockets at u=18, v=20 & v=103 (Z=15 & Z=98 since origin Z=-5!) -> bed bx=130-18=112, by=20 & 103!
    #   SideWall front u=[26..42] & [88..104] at v=0 -> bed bx=[88..104] & [26..42] at by=[0..5.15] (mortise!)
    #   SideWall front magnet pockets at u=18, v=20 & v=103 -> bed bx=130-18=112, by=20 & 103!
    # DOUBLE-CHECK SYMMETRY:
    #   BackWall u=0 meets SideWall u=0 along vertical Z-axis!
    #   In front view: BackWall u=18 is 18 mm right of X=0 (i.e. X=+18). SideWall u=18 is 18 mm from Y=0 (i.e. Y=+18).
    #   Mirrored onto bed: BOTH have u=0 at bx=130, so u=18 is at bx=112!
    #   AND Floor's v=0 tabs are symmetric ([26..42] and [88..104]), so mirroring in X maps [26..42] <-> [88..104] identically!

    # --- 1A. Panel_XY_Floor ---
    ox, oy = 8.0, 8.0
    cmds.append({"command": "component.create", "params": {"name": "Panel_XY_Floor", "parent": "root", "activate": True}})
    cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": "Floor_Base_Sk"}})
    cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [ox, oy], "p1": [ox + 130.0, oy + 130.0]}})
    # 2x Back-Wall registration tenons along by=0 (protruding -Y by 5.0 mm)
    for tx0, tx1 in [(26.0, 42.0), (88.0, 104.0)]:
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [ox + tx0, oy - 5.0], "p1": [ox + tx1, oy + 0.5]}})
    # 2x Side-Wall registration tenons along bx=130 (protruding +X by 5.0 mm)
    for ty0, ty1 in [(26.0, 42.0), (88.0, 104.0)]:
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [ox + 129.5, oy + ty0], "p1": [ox + 135.0, oy + ty1]}})
    cmds.append({"command": "sketch.finish", "params": {}})
    cmds.append({"command": "solid.extrude", "params": {
        "sketch": "Floor_Base_Sk", "distance": "5.0 mm", "direction": "positive",
        "operation": "new", "body_name": "Panel_XY_Floor_White", "name": "Floor_Base_Ext",
    }})
    # Flush Black ChArUco inlay on Z=0..0.40 mm
    floor_rects = merge_rects_bed_mirrored(spec["corner_panels"]["Panel_XY_Floor"]["black_rects_uv"], 130.0)
    add_inlay_part_cmds(cmds, prefix="Floor", white_body="Panel_XY_Floor_White", black_prefix="Floor_Black", ox=ox, oy=oy, rects_bed=floor_rects)
    white_bodies.append("Panel_XY_Floor_White")
    black_prefixes.append("Floor_Black")

    # --- 1B. Panel_XZ_BackWall & 1C. Panel_YZ_SideWall ---
    # CRITICAL RIGHT-HANDEDNESS CHECK:
    #   - Panel_XZ_BackWall faces +Y (origin [130, 0, -5], u=-X, v=+Z -> u x v = +Y toward camera!):
    #     Vertical corner seam X=0 is at u=130 -> mirrored onto bed at bx = 130 - 130 = 0 -> magnet pockets at bx = 18.0 mm!
    #   - Panel_YZ_SideWall faces +X (origin [0, 0, -5], u=+Y, v=+Z -> u x v = +X toward camera!):
    #     Vertical corner seam Y=0 is at u=0 -> mirrored onto bed at bx = 130 - 0 = 130 -> magnet pockets at bx = 112.0 mm!
    for pname, short, pox, poy, mag_bx in [
        ("Panel_XZ_BackWall", "BackWall", 146.0, 8.0,   18.0),
        ("Panel_YZ_SideWall", "SideWall", 8.0,   146.0, 112.0),
    ]:
        wb = f"{pname}_White"
        bp = f"{short}_Black"
        cmds.append({"command": "component.create", "params": {"name": pname, "parent": "root", "activate": True}})
        cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": f"{short}_Base_Sk"}})
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [pox, poy], "p1": [pox + 130.0, poy + 130.0]}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"{short}_Base_Sk", "distance": "5.0 mm", "direction": "positive",
            "operation": "new", "body_name": wb, "name": f"{short}_Base_Ext",
        }})
        # Cut 2x interlocking bottom mortises along by=0 (Z=0..5.0 thru) matching Floor's 16x5 mm tenons (+0.15 mm clearance/side!)
        cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": f"{short}_Mortise_Sk"}})
        for mx0, mx1 in [(25.85, 42.15), (87.85, 104.15)]:
            cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [pox + mx0, poy - 0.5], "p1": [pox + mx1, poy + 5.15]}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"{short}_Mortise_Sk", "distance": "5.5 mm", "direction": "positive",
            "operation": "cut", "targets": [wb], "name": f"{short}_Mortise_Cut",
        }})
        # Cut 2x Ø10.30 x 3.20 mm magnet pockets on BACK face (Z=5.0 down to Z=1.80 mm!) at mag_bx (18 mm from vertical corner seam), by=20 & 103
        cmds.append({"command": "construct.plane.offset", "params": {"base": "XY", "offset": "5.0 mm", "name": f"{short}_BackPln"}})
        cmds.append({"command": "sketch.create", "params": {"plane": f"{short}_BackPln", "name": f"{short}_Mag_Sk"}})
        for my in [20.0, 103.0]:
            cmds.append({"command": "sketch.circle.center", "params": {"center": [pox + mag_bx, poy + my], "diameter": MAG_D}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"{short}_Mag_Sk", "distance": f"{MAG_DEPTH:.2f} mm", "direction": "negative",
            "operation": "cut", "targets": [wb], "name": f"{short}_Mag_Cut",
        }})
        # Flush Black ChArUco inlay on Z=0..0.40 mm
        prects = merge_rects_bed_mirrored(spec["corner_panels"][pname]["black_rects_uv"], 130.0)
        add_inlay_part_cmds(cmds, prefix=short, white_body=wb, black_prefix=bp, ox=pox, oy=poy, rects_bed=prects)
        white_bodies.append(wb)
        black_prefixes.append(bp)

    # =========================================================================
    # 2. 2x 90.00-DEG MAGNETIC CORNER CLAMP L-BRACKETS (DROP-IN MAGNET SLOTS, 0% OVERHANG!)
    # =========================================================================
    # Each L-bracket wraps the outer back corner (X<0, Y<0) of BackWall (Y=-5) & SideWall (X=-5):
    #   Inner corner at (0, 0) corresponds to wall back corner (-5, -5).
    #   Leg A runs +X from 0..34 mm (thickness 9.0 mm along -Y -> Y in [-9, 0]), wall magnet center is at X = 18 + 5 = 23.0 mm!
    #   Leg B runs +Y from 0..34 mm (thickness 9.0 mm along -X -> X in [-9, 0]), wall magnet center is at Y = 18 + 5 = 23.0 mm!
    #   Top-loading vertical drop-in magnet pockets (10.35 x 3.30 mm, depth 12.0 mm from Z=16 down to Z=4.0 -> 0% overhangs!)
    #   placed 0.80 mm behind the inner seating faces so 10x3 mm neodymium magnets pull straight through 0.80 mm solid PLA!
    cmds.append({"command": "component.create", "params": {"name": "Corner_Clamps_90deg", "parent": "root", "activate": True}})
    for idx, (cx, cy) in enumerate([(146.0, 146.0), (194.0, 146.0)], start=1):
        cb = f"Corner_Clamp_90deg_{idx}"
        # Place outer corner at (cx, cy), inner corner at (cx+9, cy+9), tips at (cx+43, cy+43) -> 43x43 mm
        l_pts = [
            [cx, cy], [cx + 43.0, cy], [cx + 43.0, cy + 9.0],
            [cx + 9.0, cy + 9.0], [cx + 9.0, cy + 43.0], [cx, cy + 43.0],
        ]
        cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": f"Clamp{idx}_Sk"}})
        cmds.append({"command": "sketch.line", "params": {"points": l_pts, "closed": True, "infer": False}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"Clamp{idx}_Sk", "distance": "16.0 mm", "direction": "positive",
            "operation": "new", "body_name": cb, "name": f"Clamp{idx}_Ext",
        }})
        # Cut 2x top-loading vertical drop-in magnet slots (Z=16 down to Z=4 -> leaves 4 mm solid base, 0.80 mm front wall, 0% overhang!)
        # Wall magnet center = 23.0 mm from inner corner (cx+9, cy+9) -> center at cx+32.0 (Leg A) and cy+32.0 (Leg B)!
        cmds.append({"command": "construct.plane.offset", "params": {"base": "XY", "offset": "16.0 mm", "name": f"Clamp{idx}_TopPln"}})
        cmds.append({"command": "sketch.create", "params": {"plane": f"Clamp{idx}_TopPln", "name": f"Clamp{idx}_MagSlots_Sk"}})
        # Leg A slot: X in [cx+32-5.2, cx+32+5.2], Y in [cy+9-0.8-3.3, cy+9-0.8] = [cy+4.9, cy+8.2]
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [cx + 26.8, cy + 4.9], "p1": [cx + 37.2, cy + 8.2]}})
        # Leg B slot: X in [cx+4.9, cx+8.2], Y in [cy+26.8, cy+37.2]
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [cx + 4.9, cy + 26.8], "p1": [cx + 8.2, cy + 37.2]}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"Clamp{idx}_MagSlots_Sk", "distance": "12.0 mm", "direction": "negative",
            "operation": "cut", "targets": [cb], "name": f"Clamp{idx}_MagSlots_Cut",
        }})
        white_bodies.append(cb)

    # =========================================================================
    # 3. iGAGING SMART ORIGINCAL CALIPER BEAM CLIP (ID 70, 28x28 mm, 0% OVERHANG!)
    # =========================================================================
    # Base plate: 28x28x4.2 mm (Z=0..4.2), flush Black inlay on Z=0..0.40 mm.
    # Back U-channel guide rails: 2 parallel walls rising Z=4.2..8.2 mm with 16.25 mm clear channel for 16.0x3.6 mm steel beam!
    # Centered Ø10.30x3.20 mm magnet pocket in channel floor (Z=4.2 down to Z=1.0 -> 1.0 mm solid floor above bed!).
    c_ox, c_oy = 244.0, 148.0
    cmds.append({"command": "component.create", "params": {"name": "Caliper_Clip_OriginCal", "parent": "root", "activate": True}})
    cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": "CalClip_Base_Sk"}})
    cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [c_ox, c_oy], "p1": [c_ox + 28.0, c_oy + 28.0]}})
    cmds.append({"command": "sketch.finish", "params": {}})
    cmds.append({"command": "solid.extrude", "params": {
        "sketch": "CalClip_Base_Sk", "distance": "4.2 mm", "direction": "positive",
        "operation": "new", "body_name": "Caliper_Clip_70_White", "name": "CalClip_Base_Ext",
    }})
    # 2x guide walls along X (beam slides along X, beam width 16.25 mm along Y centered at c_oy+14.0 -> walls at [0..5.875] & [22.125..28.0])
    cmds.append({"command": "construct.plane.offset", "params": {"base": "XY", "offset": "4.2 mm", "name": "CalClip_TopPln"}})
    cmds.append({"command": "sketch.create", "params": {"plane": "CalClip_TopPln", "name": "CalClip_Rails_Sk"}})
    cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [c_ox, c_oy], "p1": [c_ox + 28.0, c_oy + 5.875]}})
    cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [c_ox, c_oy + 22.125], "p1": [c_ox + 28.0, c_oy + 28.0]}})
    cmds.append({"command": "sketch.finish", "params": {}})
    cmds.append({"command": "solid.extrude", "params": {
        "sketch": "CalClip_Rails_Sk", "distance": "4.0 mm", "direction": "positive",
        "operation": "join", "targets": ["Caliper_Clip_70_White"], "name": "CalClip_Rails_Ext",
    }})
    # Centered Ø10.30 x 3.20 mm magnet pocket (Z=4.2 down to Z=1.0!)
    cmds.append({"command": "sketch.create", "params": {"plane": "CalClip_TopPln", "name": "CalClip_Mag_Sk"}})
    cmds.append({"command": "sketch.circle.center", "params": {"center": [c_ox + 14.0, c_oy + 14.0], "diameter": MAG_D}})
    cmds.append({"command": "sketch.finish", "params": {}})
    cmds.append({"command": "solid.extrude", "params": {
        "sketch": "CalClip_Mag_Sk", "distance": f"{MAG_DEPTH:.2f} mm", "direction": "negative",
        "operation": "cut", "targets": ["Caliper_Clip_70_White"], "name": "CalClip_Mag_Cut",
    }})
    cal_rects = merge_rects_bed_mirrored(spec["caliper_clip"]["black_rects_uv"], 28.0)
    add_inlay_part_cmds(cmds, prefix="CalClip70", white_body="Caliper_Clip_70_White", black_prefix="CalClip70_Black", ox=c_ox, oy=c_oy, rects_bed=cal_rects)
    white_bodies.append("Caliper_Clip_70_White")
    black_prefixes.append("CalClip70_Black")

    # =========================================================================
    # 4. 6x MAGNETIC MINI-TAGS (24x24x4.8 mm, IDs 40..45) & 4x MICRO PUTTY TAGS (16x16x2.4 mm, IDs 46..49)
    # =========================================================================
    # Compact 270 x 288 mm layout (X in [8..278], Y in [3..291.5] -> fits with 15+ mm margin inside H2D [25..325] shared zone!)
    mag24_positions = [
        (146.0, 192.0), (173.0, 192.0), (200.0, 192.0), (227.0, 192.0), (254.0, 192.0),
        (146.0, 221.0),
    ]
    putty16_positions = [
        (256.0, 221.0), (256.0, 241.0), (256.0, 261.0), (204.0, 247.0),
    ]
    cmds.append({"command": "component.create", "params": {"name": "MiniTags_Magnetic_24mm", "parent": "root", "activate": True}})
    mag_tags = [t for t in spec["mini_tags"] if t["kind"] == "magnetic_24mm"]
    for t, (tx, ty) in zip(mag_tags, mag24_positions):
        mid = t["id"]
        wb = f"MiniTag24_{mid}_White"
        bp = f"MiniTag24_{mid}_Black"
        cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": f"MT{mid}_Sk"}})
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [tx, ty], "p1": [tx + 24.0, ty + 24.0]}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"MT{mid}_Sk", "distance": "4.8 mm", "direction": "positive",
            "operation": "new", "body_name": wb, "name": f"MT{mid}_Ext",
        }})
        cmds.append({"command": "construct.plane.offset", "params": {"base": "XY", "offset": "4.8 mm", "name": f"MT{mid}_TopPln"}})
        cmds.append({"command": "sketch.create", "params": {"plane": f"MT{mid}_TopPln", "name": f"MT{mid}_Mag_Sk"}})
        cmds.append({"command": "sketch.circle.center", "params": {"center": [tx + 12.0, ty + 12.0], "diameter": MAG_D}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"MT{mid}_Mag_Sk", "distance": f"{MAG_DEPTH:.2f} mm", "direction": "negative",
            "operation": "cut", "targets": [wb], "name": f"MT{mid}_Mag_Cut",
        }})
        trects = merge_rects_bed_mirrored(t["black_rects_uv"], 24.0)
        add_inlay_part_cmds(cmds, prefix=f"MT{mid}", white_body=wb, black_prefix=bp, ox=tx, oy=ty, rects_bed=trects)
        white_bodies.append(wb)
        black_prefixes.append(bp)

    cmds.append({"command": "component.create", "params": {"name": "MiniTags_Putty_16mm", "parent": "root", "activate": True}})
    putty_tags = [t for t in spec["mini_tags"] if t["kind"] == "putty_16mm"]
    for t, (tx, ty) in zip(putty_tags, putty16_positions):
        mid = t["id"]
        wb = f"MiniTag16_{mid}_White"
        bp = f"MiniTag16_{mid}_Black"
        cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": f"PT{mid}_Sk"}})
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [tx, ty], "p1": [tx + 16.0, ty + 16.0]}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"PT{mid}_Sk", "distance": "2.4 mm", "direction": "positive",
            "operation": "new", "body_name": wb, "name": f"PT{mid}_Ext",
        }})
        # Shallow Ø10.0 x 0.8 mm putty grip dimple on back face (Z=2.4 down to Z=1.6)
        cmds.append({"command": "construct.plane.offset", "params": {"base": "XY", "offset": "2.4 mm", "name": f"PT{mid}_TopPln"}})
        cmds.append({"command": "sketch.create", "params": {"plane": f"PT{mid}_TopPln", "name": f"PT{mid}_Dimple_Sk"}})
        cmds.append({"command": "sketch.circle.center", "params": {"center": [tx + 8.0, ty + 8.0], "diameter": 10.0}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"PT{mid}_Dimple_Sk", "distance": "0.8 mm", "direction": "negative",
            "operation": "cut", "targets": [wb], "name": f"PT{mid}_Dimple_Cut",
        }})
        trects = merge_rects_bed_mirrored(t["black_rects_uv"], 16.0)
        add_inlay_part_cmds(cmds, prefix=f"PT{mid}", white_body=wb, black_prefix=bp, ox=tx, oy=ty, rects_bed=trects)
        white_bodies.append(wb)
        black_prefixes.append(bp)

    # =========================================================================
    # 5. 3-FACE "OPTICAL CMM" TOUCH PROBE STYLUS (BODY + 3 FLUSH 24x24 TAG TILES IDs 60, 61, 62)
    # =========================================================================
    # Clean zero-support flat-bed geometry with 100% analytical tag frames & tip coordinate!
    # Stylus local frame (origin at center-back-bottom of head):
    #   - Head cross-section in YZ (extruded along X from X=0..26.0 mm, wait: better extrude along Y from Y=0..26.0 mm!):
    #     Trapezoid in XZ: bottom width 44.0 mm (X in [-22, +22], Z=0), top plateau 24.0 mm wide (X in [-12, +12]) at Z=17.0 mm?
    #     Wait: with 45 deg side slopes of length 24.0 mm (dx = dz = 24*cos45 = 16.9706 mm!):
    #       Bottom X in [-28.9706, +28.9706] (width 57.94 mm) -> way too wide?
    #       Let's use crisp 24.0 mm side faces tilted at 55 deg from horizontal (35 deg from vertical -> 0% overhang, dx=24*cos55=13.766, dz=24*sin55=19.660)!
    #       Even better: use EXACT 45 deg left/right faces (dx=16.97, dz=16.97) with 12 mm narrow bridge -> total width = 2*16.97 = 33.94 mm (super sleek pyramid roof!)
    #       Wait: if we want 3 faces (Left 45 deg, Right 45 deg, AND Front-Top 30 deg!):
    #         - Extrude a 45-deg symmetric roof prism along Y (Y in [0, 26], base X in [-19, +19], height Z=19 -> two 26.87 mm long 45-deg faces!)
    #           -> Glue Tag 60 (24x24x2.0) on Left 45 deg face, Tag 62 (24x24x2.0) on Right 45 deg face!
    #         - Join a front 30-deg upward-sloped facet block at Y in [26, 48] (Wait: 24*cos30 = 20.78 mm long, 24*sin30 = 12.0 mm tall, X in [-12.5, +12.5], 0% overhang!)
    #           -> Glue Tag 61 (24x24x2.0) on Front 30 deg sloped face!
    #         - Join the rigid tapered probe shaft extending straight out the front (+Y from Y=48 -> Y=96, total 48 mm probe reach!) resting flat on Z=0
    #           (X tapers from ±5.0 mm -> ±0.8 mm, Z tapers from 8.0 mm -> 1.6 mm -> exact calibrated conical touch point at (0, 96.0, 0.80)!)
    #   CHECK DIMENSIONS OF STYLUS_CORE ON BED:
    #     Width along X = 38.0 mm (X in [-19, +19]), Length along Y = 96.0 mm (Y in [0, 96])!
    #     Rotate 90 deg on bed -> 96.0 mm along X (X in [146..242]), 38.0 mm along Y (Y in [246..284])!
    #     ZERO overlap with everything else on the plate! (Wait: check MiniTag_16 ends Y=240; Panel_YZ ends X=138!)
    cmds.append({"command": "component.create", "params": {"name": "Optical_CMM_Stylus", "parent": "root", "activate": True}})

    # 3x flush-inlaid 24x24x2.0 mm Stylus Tags (IDs 60, 61, 62) in Row C (Y=221..245, X=173..251)!
    stylus_tag_pos = [(173.0, 221.0), (200.0, 221.0), (227.0, 221.0)]
    for fobj, (tx, ty) in zip(spec["stylus"]["faces"], stylus_tag_pos):
        mid = fobj["id"]
        wb = f"StylusTag_{mid}_White"
        bp = f"StylusTag_{mid}_Black"
        cmds.append({"command": "sketch.create", "params": {"plane": "XY", "name": f"ST{mid}_Sk"}})
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [tx, ty], "p1": [tx + 24.0, ty + 24.0]}})
        cmds.append({"command": "sketch.finish", "params": {}})
        cmds.append({"command": "solid.extrude", "params": {
            "sketch": f"ST{mid}_Sk", "distance": "2.0 mm", "direction": "positive",
            "operation": "new", "body_name": wb, "name": f"ST{mid}_Ext",
        }})
        trects = merge_rects_bed_mirrored(fobj["black_rects_uv"], 24.0)
        add_inlay_part_cmds(cmds, prefix=f"ST{mid}", white_body=wb, black_prefix=bp, ox=tx, oy=ty, rects_bed=trects)
        white_bodies.append(wb)
        black_prefixes.append(bp)

    # Stylus_Core body laid along +X at X_origin = 146.0, Y_center = 266.0 (Y in [245, 287], X in [146, 242]):
    #   Part 1: Rear 45-deg roof prism (X in [146, 172], length 26 mm along X; YZ trapezoid Y=[246..286] (40 mm wide) -> flat top Y=[257..275] at Z=15.0 -> wait:
    #     For exact 45-deg slopes of length 24.04 mm (dY = dZ = 17.0 mm) + clean 10.0 mm flat ridge at Z=17.0:
    #       Base Y in [syc - 22.0, syc + 22.0] (44 mm wide, fits Y=[244..288]), Top plateau Y in [syc - 5.0, syc + 5.0] at Z=17.0 mm!
    #       (At Y = +/-12.5 mm, roof height is 17.0 - 7.5 = 9.5 mm; even cleaner: set top plateau Y in [syc - 12.5, syc + 12.5] -> base ±29.5 too wide?
    #       NO! Make rear roof base ±18.0 mm, peak Z=18.0 (45 deg faces 25.46 mm long) AND keep front 30-deg slope INSIDE the triangle OR use a clean 14 mm top plateau at Z=14.0 (base ±19.0? No, for 45 deg base = 12.5 + 17.0 = 29.5 -> just make front 30-deg block narrow? No, Tag 61 is 24 mm wide so Y in [±12.0]!).
    #       LOOK HOW SIMPLE: Make rear 45-deg slopes start at Z=0..17.0 with base ±22.0 and top plateau ±5.0 (Z=17.0), AND taper the front 30-deg block from Z=16.5 down to Z=4.5!
    #       Wait: even cleaner, make Stylus_Core ONE sleek continuous symmetric body where:
    #         - Rear 45-deg roof (X=[146..172], 26 mm long): trapezoid base Y=[syc-21.5, syc+21.5], top Y=[syc-4.5, syc+4.5] at Z=17.0 -> BOTH 45-deg faces are EXACTLY 24.04 mm x 26.0 mm (zero overhang!), AND
    #         - Front 30-deg ramp (X=[172..192.7846], 20.7846 mm long, width Y=[syc-12.5, syc+12.5] = 25.0 mm): starts at Z=16.5 (sloping 30.00 deg down to Z=4.50 at X=192.7846 -> EXACT 24.00 mm x 25.0 mm flat face for Tag 61!), WITH its vertical back wall X=172 neatly chamfered OR seamlessly seated against a 25x16.5 mm vertical backstop step at X=172!
    #         - Probe shaft (X=[192.7846..242.0], 49.2154 mm reach): starts FLUSH at X=192.7846 (width 10.0 mm, height 4.50 mm -> 0.00 mm poke-through into Tag 61!) tapering straight to sharp 1.6x1.6 mm touch tip at X=242.0, Z=0.80!
    sx0, syc = 146.0, 270.0
    # Part 1: Rear 45-deg truncated roof prism (exact 24.04 mm 45-deg side faces + clean 9 mm flat spine!)
    cmds.append({"command": "construct.plane.offset", "params": {"base": "YZ", "offset": f"{sx0:.2f} mm", "name": "Stylus_Rear_Pln"}})
    cmds.append({"command": "sketch.create", "params": {"plane": "Stylus_Rear_Pln", "name": "Stylus_Roof_Sk"}})
    cmds.append({"command": "sketch.line", "params": {
        "points": [[syc - 21.5, 0.0], [syc + 21.5, 0.0], [syc + 4.5, 17.0], [syc - 4.5, 17.0]],
        "closed": True, "infer": False,
    }})
    cmds.append({"command": "sketch.finish", "params": {}})
    cmds.append({"command": "solid.extrude", "params": {
        "sketch": "Stylus_Roof_Sk", "distance": "26.0 mm", "direction": "positive",
        "operation": "new", "body_name": "Stylus_Core", "name": "Stylus_Roof_Ext",
    }})
    # Part 2: Mid 30.00-deg upward-sloped face block (X=172.0 -> 192.7846, Z=16.5 -> 4.50, exact 24.00 mm slope length!)
    x_mid0 = sx0 + 26.0                                    # 172.0000
    x_mid1 = x_mid0 + 24.0 * math.cos(math.radians(30.0))  # 192.7846
    x_tip  = x_mid1 + 49.2154                              # 242.0000 (exact 96.00 mm total length!)

    cmds.append({"command": "construct.plane.offset", "params": {"base": "YZ", "offset": f"{x_mid0:.4f} mm", "name": "Stylus_Mid0_Pln"}})
    cmds.append({"command": "sketch.create", "params": {"plane": "Stylus_Mid0_Pln", "name": "Stylus_Mid0_Sk"}})
    cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [syc - 12.5, 0.0], "p1": [syc + 12.5, 16.5]}})
    cmds.append({"command": "sketch.finish", "params": {}})

    cmds.append({"command": "construct.plane.offset", "params": {"base": "YZ", "offset": f"{x_mid1:.4f} mm", "name": "Stylus_Mid1_Pln"}})
    cmds.append({"command": "sketch.create", "params": {"plane": "Stylus_Mid1_Pln", "name": "Stylus_Mid1_Sk"}})
    cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [syc - 12.5, 0.0], "p1": [syc + 12.5, 4.5]}})
    cmds.append({"command": "sketch.finish", "params": {}})

    cmds.append({"command": "solid.loft", "params": {
        "sections": [{"sketch": "Stylus_Mid0_Sk"}, {"sketch": "Stylus_Mid1_Sk"}],
        "operation": "join", "targets": ["Stylus_Core"], "name": "Stylus_Slope30_Loft",
    }})

    # Part 3: Rigid tapered probe tip emerging FLUSH from the 4.50 mm front toe (zero poke-through into Tag 61!)
    cmds.append({"command": "construct.plane.offset", "params": {"base": "YZ", "offset": f"{x_mid1 - 1.5:.4f} mm", "name": "Stylus_Tip0_Pln"}})
    cmds.append({"command": "sketch.create", "params": {"plane": "Stylus_Tip0_Pln", "name": "Stylus_Tip0_Sk"}})
    cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [syc - 5.0, 0.0], "p1": [syc + 5.0, 4.5]}})
    cmds.append({"command": "sketch.finish", "params": {}})

    cmds.append({"command": "construct.plane.offset", "params": {"base": "YZ", "offset": f"{x_tip:.4f} mm", "name": "Stylus_Tip1_Pln"}})
    cmds.append({"command": "sketch.create", "params": {"plane": "Stylus_Tip1_Pln", "name": "Stylus_Tip1_Sk"}})
    cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [syc - 0.8, 0.0], "p1": [syc + 0.8, 1.6]}})
    cmds.append({"command": "sketch.finish", "params": {}})

    cmds.append({"command": "solid.loft", "params": {
        "sections": [{"sketch": "Stylus_Tip0_Sk"}, {"sketch": "Stylus_Tip1_Sk"}],
        "operation": "join", "targets": ["Stylus_Core"], "name": "Stylus_Tip_Loft",
    }})
    white_bodies.append("Stylus_Core")

    # Assign Matte White to all White bodies & Matte Black will be assigned after getting exact body names!
    cmds.append({"command": "component.activate", "params": {"component": 0}})
    cmds.append({"command": "appearance.assign", "params": {"bodies": white_bodies, "color": MATTE_WHITE}})

    print(f"Building Photo_Metrology_Kit.sc ({len(cmds)} commands)...")
    ev = SC.run_script(cmds, save_file=str(OUT_SC))
    print(f"Build 1 finished in {time.time()-t0:.1f}s | bodies={len(ev.get('bodies',[]))} | errors={ev.get('errors')}")
    assert not ev.get("errors"), f"CAD errors: {ev.get('errors')}"

    all_bodies = [b["name"] for b in ev.get("bodies", [])]
    black_bodies = [b for b in all_bodies if b not in white_bodies]
    print(f"White bodies ({len(white_bodies)}): {white_bodies[:5]}...")
    print(f"Black inlay bodies ({len(black_bodies)})")

    # Assign Matte Black appearance to all black inlay bodies + export White & Black combined STLs!
    white_stl = EXP_DIR / "Metrology_Kit_White.stl"
    black_stl = EXP_DIR / "Metrology_Kit_Black.stl"
    ev2 = SC.run_script([
        {"command": "appearance.assign", "params": {"bodies": black_bodies, "color": MATTE_BLACK}},
        {"command": "file.export_stl", "params": {"path": str(white_stl), "bodies": white_bodies}},
        {"command": "file.export_stl", "params": {"path": str(black_stl), "bodies": black_bodies}},
    ], in_file=str(OUT_SC), save_file=str(OUT_SC))
    assert not ev2.get("errors"), f"Export errors: {ev2.get('errors')}"

    mw = trimesh.load(str(white_stl))
    mb = trimesh.load(str(black_stl))
    print(f"Metrology_Kit_White.stl: WT={mw.is_watertight} vol={mw.volume/1000:.2f} cm3 (~{mw.volume/1000*1.24:.1f}g PLA) bounds={mw.bounds.round(2).tolist()}")
    print(f"Metrology_Kit_Black.stl: WT={mb.is_watertight} vol={mb.volume/1000:.2f} cm3 (~{mb.volume/1000*1.24:.1f}g PLA) bounds={mb.bounds.round(2).tolist()}")

    # Record exact analytical 3D stylus tag corners & probe tip in kit_spec.json!
    # Stylus local frame: Origin = (sx0, syc, 0), +X along probe axis toward tip at (96.0, 0.0, 0.80)!
    # Tag thickness = 2.0 mm glued flat onto each face (so tag front face is offset +2.0 mm along face normal!):
    #   Face 60 (Left -Y 45 deg): normal = (0, -s45, s45), center on prism = (13.0, -9.5, 9.5) + 2.0*normal
    #   Face 62 (Right +Y 45 deg): normal = (0, +s45, s45), center on prism = (13.0, +9.5, 9.5) + 2.0*normal
    #   Face 61 (Front +X 30 deg): normal = (+0.5, 0, +c30), center on slope = (26 + 10.3923, 0.0, 8.0) + 2.0*normal
    s45 = math.sqrt(0.5)
    c30 = math.cos(math.radians(30.0))
    spec["stylus"]["local_frame_note"] = "Origin at rear bottom center of Stylus_Core; +X points toward conical touch tip"
    spec["stylus"]["tip_xyz_mm"] = [96.0, 0.0, 0.80]
    spec["stylus"]["face_poses"] = {
        "60": {"center_xyz": [13.0, round(-13.0 - 2.0*s45, 4), round(8.5 + 2.0*s45, 4)], "u_axis": [1.0, 0.0, 0.0], "v_axis": [0.0, round(s45, 5), round(s45, 5)], "normal": [0.0, round(-s45, 5), round(s45, 5)]},
        "61": {"center_xyz": [round(36.3923 + 1.0, 4), 0.0, round(10.5 + 2.0*c30, 4)], "u_axis": [0.0, 1.0, 0.0], "v_axis": [round(-c30, 5), 0.0, 0.5], "normal": [0.5, 0.0, round(c30, 5)]},
        "62": {"center_xyz": [13.0, round(13.0 + 2.0*s45, 4), round(8.5 + 2.0*s45, 4)], "u_axis": [-1.0, 0.0, 0.0], "v_axis": [0.0, round(-s45, 5), round(s45, 5)], "normal": [0.0, round(s45, 5), round(s45, 5)]},
    }
    SPEC_PATH.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"Updated {SPEC_PATH} with exact analytical 3D stylus coordinates! Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    build_kit()
