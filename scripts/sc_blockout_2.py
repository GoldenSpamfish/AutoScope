"""Pass 2 Clean-Sheet Blockout Concept 2: Open Sculpted Plate / Zero Box Cages (`Fridge_Bracket` Style).

Builds `cad/blockout_2_openplate.sc` completely clean-sheet from `cad/parts/00_*.sc` ONLY:
  - ZERO boxy servo enclosures anywhere!
  - XY Stage Mod (32:32 @ m=1.0 mm, C=32.0 mm, X_max=93.5 mm <= 94 mm):
      * `B2_XY_OpenDeck_Carrier`: Monolithic sculpted horizontal upper deck (9.35 mm thick, Bay 1/2
        alignment lugs) + open underside Servo Y shelf (Servo Y 100% open on -Z/-Y/-X/+Y!) +
        continuous 372 mm^2 rear vertical spine wall stepping down to an open lower wing for
        90-deg-rotated Servo X (Servo X 100% open on +X/-Y/-X with +7.0 mm top headroom!).
      * `B2_XY_FrontRight_Saddle`: 2-piece Front+Right saddle clamp with explicit 2.20 mm vertical
        pinch seam gap (Z=[130.0, 132.2]) — zero preload short-circuit, full Stage_X dX=0..+60 mm clearance!
      * 4 plain pitch cylinders (Ø31.90 visual OD for 0.10 mm clean pitch daylight, 8 mm wide) + plain sleeves.
  - Focus Mod (24:36 @ m=1.25 mm, C=37.5 mm):
      * `B2_Focus_OpenLPlate_Left`: 360-deg upper-spine collar left half (Z=[155.5, 182.0], clearing
        Z-stop thumbscrew) transitioning via 424 mm^2 root into ONE open vertical 8.0 mm sculpted L-plate
        (rear web ONLY at Y=[106.0, 114.0] + open front servo flange at X=[-66.5, -62.9]) — ZERO box cage,
        infinite -Y/+Z access + 4.80 mm in-situ +X withdrawal clearance (> 3.9 mm horn)!
      * `B2_Focus_Collar_Right`: Matching 360-deg collar right half with explicit 2.20 mm front & rear
        split seams (X=[-1.1, +1.1]) — zero preload short-circuit!
      * 2 plain pitch cylinders (Ø44.90 & Ø29.90, 8 mm wide) + plain Fine Focus split sleeve.

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_blockout_2
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import scripts.sc_helpers as SC

OUT_SC = SC.CAD_DIR / "blockout_2_openplate.sc"
META_JSON = SC.REPO_ROOT / "scans" / "analysis" / "blockout_2_meta.json"
SNAP_DIR = Path(r"C:\Users\Fish\.gemini\antigravity\brain\7367a685-5476-4dcc-97d4-f5c587914017\scratch\blockout_2")

# Distinct Concept 2 Palette: Forest/Teal-Slate plates + Lighter Sage clamps + Amber knob gears + Cyan pinions
COLOR_B2_PLATE = [42, 108, 102]
COLOR_B2_CLAMP = [68, 140, 130]
COLOR_B2_KNOB_GEAR = SC.COLOR_AMBER_ORANGE   # [224, 132, 34]
COLOR_B2_PINION = SC.COLOR_TEAL_CYAN         # [36, 152, 162]

# Key World Reference Constants (directly from Tier-0 `00_*.sc`)
KX, KY = 45.5, 24.5                  # XY coaxial knobs axis
FOCUS_Y, FOCUS_Z = 90.5, 98.0        # Focus coaxial knobs axis

# Gear Specs (rough massing pitch cylinders: -0.10 mm visual OD for crisp 0.10 mm daylight at pitch circle)
XY_C = 32.0                          # 32:32 @ m=1.0 mm
XY_PITCH_D = 32.0
XY_VIS_D = 31.90
GEAR_W = 8.0

FOCUS_C = 37.5                       # 24:36 @ m=1.25 mm
FOCUS_KNOB_PITCH_D = 45.0
FOCUS_KNOB_VIS_D = 44.90
FOCUS_PIN_PITCH_D = 30.0
FOCUS_PIN_VIS_D = 29.90

# Exact Servo Centerlines & Poses
SY_X, SY_Y = KX, KY - XY_C           # (45.5, -7.5), horn +Z at Z=109.90 -> origin Z=89.00
SY_Z0 = 89.00

SX_X, SX_Y = KX + XY_C, KY           # (77.5, 24.5), 90-deg rotated (180° around Y), horn -Z at Z=71.60 -> origin Z=92.50
SX_Z0 = 92.50

SF_X0 = -45.80                       # Horn -X at X=-66.70, front case X=-62.80, rear idler X=-25.80 (+4.80 mm clear of lower neck!)
SF_Y, SF_Z = FOCUS_Y, FOCUS_Z + FOCUS_C  # (90.5, 135.5)

# Clamp Seam Gaps (>= 2.0 mm explicit non-short-circuiting air gaps!)
XY_CLAMP_SEAM_MM = 2.20              # Z = [130.00, 132.20]
FOCUS_CLAMP_SEAM_MM = 2.20           # X = [-1.10, +1.10]


def _xy(z: float, ox: float = 0.0, oy: float = 0.0) -> Dict[str, Any]:
    return {"origin": [ox, oy, z], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz(y: float, ox: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """Explicit XZ plane with x_dir=+X, y_dir=+Z (normal = -Y)."""
    return {"origin": [ox, y, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz(x: float, oy: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """Explicit YZ plane with x_dir=+Y, y_dir=+Z (normal = +X)."""
    return {"origin": [x, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _rect_box_z(
    cmds: List[SC.Cmd],
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    op: str = "new",
    body: str,
    feats: List[str],
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.extend([
        SC.cmd("sketch.create", plane=_xy(z0), name=sk),
        SC.cmd("sketch.rectangle.two_point", p0=[x0, y0], p1=[x1, y1]),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{z1 - z0:.4f} mm",
            direction="positive",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        ),
    ])
    feats.extend([sk, ex])


def _cyl_z(
    cmds: List[SC.Cmd],
    name: str,
    cx: float,
    cy: float,
    dia: float,
    z0: float,
    z1: float,
    *,
    op: str = "new",
    body: str,
    feats: List[str],
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.extend([
        SC.cmd("sketch.create", plane=_xy(z0, cx, cy), name=sk),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter=f"{dia:.4f} mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{z1 - z0:.4f} mm",
            direction="positive",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        ),
    ])
    feats.extend([sk, ex])


def _cyl_x(
    cmds: List[SC.Cmd],
    name: str,
    cy: float,
    cz: float,
    dia: float,
    x0: float,
    x1: float,
    *,
    op: str = "new",
    body: str,
    feats: List[str],
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.extend([
        SC.cmd("sketch.create", plane=_yz(x0, cy, cz), name=sk),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter=f"{dia:.4f} mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{x1 - x0:.4f} mm",
            direction="positive",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        ),
    ])
    feats.extend([sk, ex])


def _poly_z(
    cmds: List[SC.Cmd],
    name: str,
    pts: Sequence[Sequence[float]],
    z0: float,
    z1: float,
    *,
    op: str = "new",
    body: str,
    feats: List[str],
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.extend([
        SC.cmd("sketch.create", plane=_xy(z0), name=sk),
        SC.cmd("sketch.line", points=[[round(float(p[0]), 4), round(float(p[1]), 4)] for p in pts], closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{z1 - z0:.4f} mm",
            direction="positive",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        ),
    ])
    feats.extend([sk, ex])


def _poly_y(
    cmds: List[SC.Cmd],
    name: str,
    pts_xz: Sequence[Sequence[float]],
    y0: float,
    y1: float,
    *,
    op: str = "new",
    body: str,
    feats: List[str],
) -> None:
    """Extrude an XZ polygon along +Y from y0 to y1 (plane normal is -Y -> direction='negative')."""
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.extend([
        SC.cmd("sketch.create", plane=_xz(y0), name=sk),
        SC.cmd("sketch.line", points=[[round(float(p[0]), 4), round(float(p[1]), 4)] for p in pts_xz], closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{y1 - y0:.4f} mm",
            direction="negative",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        ),
    ])
    feats.extend([sk, ex])


def _build_xy_mod(cmds: List[SC.Cmd]) -> List[str]:
    """Build Concept 2 XY Open Sculpted Plate + 2-Piece Front+Right Saddle Clamp + 4 Pitch Cylinders."""
    body_carrier = "B2_XY_OpenDeck_Carrier"
    body_saddle = "B2_XY_FrontRight_Saddle"
    feats_xy: List[str] = []

    # ------------------------------------------------------------------
    # 1. `B2_XY_OpenDeck_Carrier`: Monolithic Open Sculpted Deck + Spine Wall + Stepped Lower Wing
    # ------------------------------------------------------------------
    # 1a. Main Horizontal Upper Clamping Deck (Z=[123.5, 132.85], 9.35 mm thick) under Stage_Y_Table
    #     X=[28.0, 61.0] (+2.5 mm clear of Abbe Condenser R=25.5!), Y=[-55.5, +8.5] (clears XY bushing R=8.75 at Y=24.5!)
    _rect_box_z(cmds, "XY_UpperDeck_Core", 28.0, 61.0, -55.5, 8.5, 123.5, 132.85, op="new", body=body_carrier, feats=feats_xy)

    # 1b. Front & Right Outer Clamping Bolting Ears (top Z=130.0 -> creates exact 2.20 mm vertical pinch seam to Saddle Z=132.2!)
    _rect_box_z(cmds, "XY_FrontBoltFlange", 28.0, 67.5, -61.5, -54.5, 123.5, 130.0, op="join", body=body_carrier, feats=feats_xy)
    _rect_box_z(cmds, "XY_RightBoltFlange", 60.0, 67.5, -61.5, 12.0, 123.5, 130.0, op="join", body=body_carrier, feats=feats_xy)

    # 1c. Bay 1 & Bay 2 Underside Alignment Lugs (extend smoothly into Stage_Y_Table Bays 1 & 2 with +0.5 mm clearance!)
    _rect_box_z(cmds, "XY_Bay1_Lug", 33.3, 55.2, -46.7, -24.2, 132.5, 143.5, op="join", body=body_carrier, feats=feats_xy)
    _rect_box_z(cmds, "XY_Bay2_Lug", 33.3, 55.2, -18.2, 7.3, 132.5, 143.5, op="join", body=body_carrier, feats=feats_xy)

    # 1d. Inner-Right Transition Deck strictly under Stage_Y_Table (X=[58.2, 61.0], Y=[7.0, 48.5], Z=[124.5, 132.85])
    #     Clears Upper_Y_Knob (X_max=57.75, Z<=124.0) by +0.45 mm in X & +0.50 mm in Z,
    #     and stays <= X=61.0 so the 2.20 mm vertical pinch seam (Z=[130.0, 132.2]) stays 100% unobstructed!
    _rect_box_z(cmds, "XY_RightInnerDeck", 58.2, 61.0, 7.0, 48.5, 124.5, 132.85, op="join", body=body_carrier, feats=feats_xy)
    _rect_box_z(cmds, "XY_RightInnerBridge", 58.2, 62.5, 7.0, 48.5, 124.5, 130.0, op="join", body=body_carrier, feats=feats_xy)

    # 1e. Upper Cantilever Bridge Slab connecting Front Deck to Rear Spine Wall (X=[62.2, 93.5], Z=[119.0, 130.0])
    #     Sculpted diagonal sweep from (62.2, -24.0) -> (93.5, +14.0) -> (93.5, 48.5) -> (62.2, 48.5)!
    #     Leaves +6.5 mm vertical headroom above Servo X idler (Z=112.50) — > 3.9 mm horn!
    #     Horizontal cross-section at Y=24.5: X=[62.2, 93.5] (31.3 x 11.0 = 344.3 mm^2) + InnerDeck/Bridge (31.6 mm^2) = 375.9 mm^2!
    _poly_z(
        cmds,
        "XY_UpperCantilever_Plate",
        [
            [62.2, -24.0],
            [67.5, -24.0],
            [93.5, 14.0],
            [93.5, 48.5],
            [62.2, 48.5],
        ],
        119.0,
        130.0,
        op="join",
        body=body_carrier,
        feats=feats_xy,
    )

    # 1f. Open Servo-Y Mounting Shelf + Monolithic Riser Web (ZERO box walls around Servo Y!)
    #     Riser web (Y=[-35.0, -24.8], X=[30.0, 67.5], Z=[109.5, 123.8]): 37.5 x 10.2 = 382.5 mm^2, clears Pinion Y (Y_min=-23.45) by +1.35 mm!
    #     Open mounting shelf (Z=[106.1, 109.7], 3.6 mm thick): Servo Y bolts from below, 100% open on -Z, -Y, -X, +Y!
    _rect_box_z(cmds, "XY_ServoY_RiserWeb", 30.0, 67.5, -35.0, -24.8, 109.5, 123.8, op="join", body=body_carrier, feats=feats_xy)
    _rect_box_z(cmds, "XY_ServoY_OpenShelf", 30.0, 61.5, -44.5, 5.0, 106.1, 109.7, op="join", body=body_carrier, feats=feats_xy)
    #     Central Ø21.0 mm horn bore + 4x M2.5 bolt clearance holes on Servo Y shelf
    _cyl_z(cmds, "XY_ServoY_HornBore", SY_X, SY_Y, 21.0, 105.5, 110.5, op="cut", body=body_carrier, feats=feats_xy)
    for idx, (bx, by) in enumerate([(SY_X - 11, SY_Y + 8), (SY_X + 11, SY_Y + 8), (SY_X - 11, SY_Y - 32), (SY_X + 11, SY_Y - 32)], 1):
        _cyl_z(cmds, f"XY_ServoY_M25_{idx}", bx, by, 2.8, 105.5, 110.5, op="cut", body=body_carrier, feats=feats_xy)

    # 1g. Continuous Monolithic Rear Vertical Spine Wall (X=[62.5, 93.5], Y=[36.5, 48.5], Z=[71.8, 120.0])
    #     Cross-section: 31.0 mm x 12.0 mm = 372.0 mm^2 (>= 350 mm^2 target!)
    #     Leaves Servo X 100% OPEN on +X, -Y, and -X, and clears Pinion X (Z_max=71.5) by +0.3 mm!
    _rect_box_z(cmds, "XY_RearSpineWall", 62.5, 93.5, 36.5, 48.5, 71.8, 120.0, op="join", body=body_carrier, feats=feats_xy)

    # 1h. Stepped Open Lower Wing Plate for 90-deg-rotated Servo X (X_max = 93.5 mm <= 94.0 mm!)
    #     Mounting flange Z=[71.8, 75.4] (3.6 mm thick right above Pinion X Z_max=71.5) + thickened front/rear stiffening skirts Z=[66.5, 75.4] (8.9 mm thick)!
    _rect_box_z(cmds, "XY_ServoX_LowerWing", 62.5, 93.5, -12.0, 48.5, 71.8, 75.4, op="join", body=body_carrier, feats=feats_xy)
    _rect_box_z(cmds, "XY_ServoX_FrontSkirt", 62.5, 93.5, -12.0, 7.0, 66.5, 72.0, op="join", body=body_carrier, feats=feats_xy)
    _rect_box_z(cmds, "XY_ServoX_RearSkirt", 62.5, 93.5, 41.5, 48.5, 66.5, 72.0, op="join", body=body_carrier, feats=feats_xy)
    #     Central Ø21.0 mm horn bore + 4x M2.5 bolt clearance holes on Servo X lower wing
    _cyl_z(cmds, "XY_ServoX_HornBore", SX_X, SX_Y, 21.0, 71.2, 76.0, op="cut", body=body_carrier, feats=feats_xy)
    for idx, (bx, by) in enumerate([(SX_X - 11, SX_Y + 8), (SX_X + 11, SX_Y + 8), (SX_X - 11, SX_Y - 32), (SX_X + 11, SX_Y - 32)], 1):
        _cyl_z(cmds, f"XY_ServoX_M25_{idx}", bx, by, 2.8, 66.0, 76.0, op="cut", body=body_carrier, feats=feats_xy)

    # 1i. 4x M3 vertical clamp bolt holes through Front & Right bolting flanges (Z=[123.5, 130.0])
    clamp_bolts_xy = [(34.0, -58.5), (54.0, -58.5), (64.3, -44.0), (64.3, -4.0)]
    for idx, (bx, by) in enumerate(clamp_bolts_xy, 1):
        _cyl_z(cmds, f"XY_Deck_M3_{idx}", bx, by, 3.4, 123.0, 130.5, op="cut", body=body_carrier, feats=feats_xy)

    # ------------------------------------------------------------------
    # 2. `B2_XY_FrontRight_Saddle`: 2-Piece Front+Right Saddle Clamp (Explicit 2.20 mm Vertical Pinch Seam!)
    # ------------------------------------------------------------------
    # Bottom face stops at Z=132.20 -> exact 2.20 mm visible pinch air gap above Carrier flange Z=130.00!
    # Front cheek (Y=[-61.5, -55.65], X=[28.0, 67.5], Z=[132.2, 155.0]) + Top grab lip (Y=[-55.65, -43.0], Z=[150.15, 155.0])
    # clears Stage_X_Carriage spring finger (Y_min=-36.0 across dX=0..+60 mm) by +7.0 mm!
    # Right cheek (X=[61.15, 67.5], Y=[-61.5, +12.0], Z=[132.2, 149.5]) stays -0.5 mm below Slide Holder Z=150.0 and +21.5 mm in front of X-Rail Y=33.5!
    _rect_box_z(cmds, "XY_Saddle_FrontWall", 28.0, 67.5, -61.5, -55.65, 132.2, 155.0, op="new", body=body_saddle, feats=feats_xy)
    _rect_box_z(cmds, "XY_Saddle_TopLip", 28.0, 61.5, -55.8, -43.0, 150.15, 155.0, op="join", body=body_saddle, feats=feats_xy)
    _rect_box_z(cmds, "XY_Saddle_RightWall", 61.15, 67.5, -56.0, 12.0, 132.2, 149.5, op="join", body=body_saddle, feats=feats_xy)
    for idx, (bx, by) in enumerate(clamp_bolts_xy, 1):
        _cyl_z(cmds, f"XY_Saddle_M3_{idx}", bx, by, 3.4, 131.8, 155.5, op="cut", body=body_saddle, feats=feats_xy)

    # ------------------------------------------------------------------
    # 3. 4 Plain Pitch Cylinders (NO teeth!) + Plain Split-Collar Knob Sleeves (XY 32:32 @ m=1.0)
    # ------------------------------------------------------------------
    # 3a. Upper Y Knob Gear Pitch Cylinder (Ø31.90 x 8 mm at Z=[110.0, 118.0]) + Split Collar Sleeve (Z=[104.0, 122.0])
    b_uy = "B2_XY_UpperY_Gear_Cyl"
    _cyl_z(cmds, "XY_UpperY_PitchCyl", KX, KY, XY_VIS_D, 110.0, 110.0 + GEAR_W, op="new", body=b_uy, feats=feats_xy)
    _cyl_z(cmds, "XY_UpperY_Sleeve", KX, KY, 28.5, 104.0, 122.0, op="join", body=b_uy, feats=feats_xy)
    _cyl_z(cmds, "XY_UpperY_Bore", KX, KY, 24.8, 103.5, 122.5, op="cut", body=b_uy, feats=feats_xy)
    _rect_box_z(cmds, "XY_UpperY_SplitSlot", KX - 0.75, KX + 0.75, KY + 10.0, KY + 17.0, 103.5, 122.5, op="cut", body=b_uy, feats=feats_xy)

    # 3b. Lower X Knob Gear Pitch Cylinder (Ø31.90 x 8 mm at Z=[63.5, 71.5]) + Split Collar Sleeve (Z=[63.5, 84.0])
    b_lx = "B2_XY_LowerX_Gear_Cyl"
    _cyl_z(cmds, "XY_LowerX_PitchCyl", KX, KY, XY_VIS_D, 63.5, 63.5 + GEAR_W, op="new", body=b_lx, feats=feats_xy)
    _cyl_z(cmds, "XY_LowerX_Sleeve", KX, KY, 22.0, 63.5, 84.0, op="join", body=b_lx, feats=feats_xy)
    _cyl_z(cmds, "XY_LowerX_Bore", KX, KY, 16.9, 63.0, 84.5, op="cut", body=b_lx, feats=feats_xy)
    _rect_box_z(cmds, "XY_LowerX_SplitSlot", KX - 0.75, KX + 0.75, KY + 7.0, KY + 17.0, 63.0, 84.5, op="cut", body=b_lx, feats=feats_xy)

    # 3c. Motor Pinion Y Pitch Cylinder (Ø31.90 x 8 mm at Z=[110.0, 118.0])
    b_py = "B2_XY_PinionY_Cyl"
    _cyl_z(cmds, "XY_PinionY_PitchCyl", SY_X, SY_Y, XY_VIS_D, 110.0, 110.0 + GEAR_W, op="new", body=b_py, feats=feats_xy)
    _cyl_z(cmds, "XY_PinionY_CenterBore", SY_X, SY_Y, 8.2, 109.5, 118.5, op="cut", body=b_py, feats=feats_xy)

    # 3d. Motor Pinion X Pitch Cylinder (Ø31.90 x 8 mm at Z=[63.5, 71.5])
    b_px = "B2_XY_PinionX_Cyl"
    _cyl_z(cmds, "XY_PinionX_PitchCyl", SX_X, SX_Y, XY_VIS_D, 63.5, 63.5 + GEAR_W, op="new", body=b_px, feats=feats_xy)
    _cyl_z(cmds, "XY_PinionX_CenterBore", SX_X, SX_Y, 8.2, 63.0, 72.0, op="cut", body=b_px, feats=feats_xy)

    cmds.extend([
        SC.assign_appearance(bodies=[body_carrier], color=COLOR_B2_PLATE),
        SC.assign_appearance(bodies=[body_saddle], color=COLOR_B2_CLAMP),
        SC.assign_appearance(bodies=[b_uy, b_lx], color=COLOR_B2_KNOB_GEAR),
        SC.assign_appearance(bodies=[b_py, b_px], color=COLOR_B2_PINION),
        SC.group_timeline("Concept 2 XY Open Sculpted Plate & Saddle", features=feats_xy),
    ])
    return [body_carrier, body_saddle, b_uy, b_lx, b_py, b_px]


def _build_focus_mod(cmds: List[SC.Cmd]) -> List[str]:
    """Build Concept 2 Focus 360-deg Upper-Spine Collar + Open Vertical 8 mm Sculpted L-Plate + 2 Pitch Cylinders."""
    body_left = "B2_Focus_OpenLPlate_Left"
    body_right = "B2_Focus_Collar_Right"
    feats_f: List[str] = []

    # ------------------------------------------------------------------
    # 1. `B2_Focus_OpenLPlate_Left`: 360-deg Collar Left Half + Open Vertical 8.0 mm Rear L-Web + Open Front Servo Flange
    #    ZERO enclosed rear/front/top box cage! XL430 bolts straight onto open -X flange with infinite -Y/+Z access
    #    and +4.80 mm in-situ +X withdrawal clearance (> 3.90 mm horn)!
    # ------------------------------------------------------------------
    # 1a. Left Spine Collar Side Wall (X=[-25.0, -17.15], Y=[71.2, 122.0], Z=[155.5, 182.0])
    #     Front face Y=71.2 clears Stage_Y_Table at dY=+15 mm (Y_max=69.50) by +1.70 mm!
    _rect_box_z(cmds, "Focus_CollarL_Side", -25.0, -17.15, 71.2, 122.0, 155.5, 182.0, op="new", body=body_left, feats=feats_f)

    # 1b. Left Spine Collar Rear Clamping Wall (X=[-25.0, -1.10], Y=[116.0, 122.0], Z=[155.5, 182.0])
    #     Stops at X=-1.10 -> creates explicit 2.20 mm rear split seam gap to Right Collar (X=+1.10)!
    _rect_box_z(cmds, "Focus_CollarL_Rear", -25.0, -1.10, 116.0, 122.0, 155.5, 182.0, op="join", body=body_left, feats=feats_f)

    # 1c. Left Spine Collar Front Arch & Side Cheek (clears Z-stop thumbscrew X=[-3.75,+3.75], Y=[66.25,73.75], Z=[155.05,171.55]!)
    #     Upper arch (Z=[172.8, 182.0]) spans X=[-25.0, -1.10] (+1.25 mm above Z-stop, 2.20 mm front split seam!)
    #     Lower cheek (Z=[155.5, 173.0]) stops at X=-5.50 (+1.75 mm clear of Z-stop X=-3.75!)
    _rect_box_z(cmds, "Focus_CollarL_FrontArch", -25.0, -1.10, 71.2, 77.20, 172.8, 182.0, op="join", body=body_left, feats=feats_f)
    _rect_box_z(cmds, "Focus_CollarL_FrontCheek", -25.0, -5.50, 71.2, 77.20, 155.5, 173.0, op="join", body=body_left, feats=feats_f)

    # 1d. Collar Root Transition Gusset (X=[-25.0, -17.15], Y=[106.0, 122.0], Z=[155.5, 182.0]) -> 16.0 x 26.5 = 424.0 mm^2 root!
    _rect_box_z(cmds, "Focus_CollarL_RootBlock", -26.0, -17.15, 106.0, 122.0, 155.5, 182.0, op="join", body=body_left, feats=feats_f)

    # 1e. Single Open Vertical 8.0 mm Sculpted Rear L-Web (Y=[106.0, 114.0] ONLY — +1.25 mm behind XL430 Y_max=104.75!)
    #     Sweeps diagonally from collar root (X=-25.0, Z=[155.5, 182.0]) down to full servo mounting height (X=-66.5, Z=[124.5, 173.0])!
    #     Clears Lower Neck (X=-21.0, Z<=155.0) by +4.0 mm and Coarse Focus Knob (Z_max=121.15) by +3.35 mm!
    #     Mid-span vertical cross-section: 8.0 mm x 52.0 mm = 416.0 mm^2 (>= 350 mm^2)!
    _poly_y(
        cmds,
        "Focus_OpenLWeb_8mm",
        [
            [-66.5, 124.5],
            [-32.0, 124.5],
            [-24.5, 155.5],
            [-22.0, 155.5],
            [-22.0, 182.0],
            [-42.0, 182.0],
            [-66.5, 173.0],
        ],
        106.0,
        114.0,
        op="join",
        body=body_left,
        feats=feats_f,
    )

    # 1f. Open Vertical Front Servo Mounting Flange (X=[-66.5, -62.9], 3.6 mm thick, Y=[75.0, 114.0], Z=[123.5, 173.0])
    #     Front edge Y=75.0 clears Stage_Y_Table at dY=+15 mm (Y_max=69.50) by +5.50 mm!
    #     XL430 front case sits at X=-62.80, horn protrudes through Ø21.0 bore to X=-66.70!
    _rect_box_z(cmds, "Focus_ServoFlange", -66.5, -62.9, 75.0, 114.0, 123.5, 173.0, op="join", body=body_left, feats=feats_f)
    _cyl_x(cmds, "Focus_HornBore", SF_Y, SF_Z, 21.0, -67.0, -62.4, op="cut", body=body_left, feats=feats_f)
    for idx, (by, bz) in enumerate([(SF_Y - 11, SF_Z - 8), (SF_Y + 11, SF_Z - 8), (SF_Y - 11, SF_Z + 32), (SF_Y + 11, SF_Z + 32)], 1):
        _cyl_x(cmds, f"Focus_Servo_M25_{idx}", by, bz, 2.8, -67.0, -62.4, op="cut", body=body_left, feats=feats_f)

    # ------------------------------------------------------------------
    # 2. `B2_Focus_Collar_Right`: Matching 360-deg Upper-Spine Collar Right Half (Explicit 2.20 mm Split Seam!)
    # ------------------------------------------------------------------
    _rect_box_z(cmds, "Focus_CollarR_Side", 17.15, 23.15, 71.2, 122.0, 155.5, 182.0, op="new", body=body_right, feats=feats_f)
    _rect_box_z(cmds, "Focus_CollarR_Rear", 1.10, 23.15, 116.0, 122.0, 155.5, 182.0, op="join", body=body_right, feats=feats_f)
    _rect_box_z(cmds, "Focus_CollarR_FrontArch", 1.10, 23.15, 71.2, 77.20, 172.8, 182.0, op="join", body=body_right, feats=feats_f)
    _rect_box_z(cmds, "Focus_CollarR_FrontCheek", 5.50, 23.15, 71.2, 77.20, 155.5, 173.0, op="join", body=body_right, feats=feats_f)

    # 3x M3 collar clamping bolt bores along X across the X=[-1.1, +1.1] split seam (1 front arch + 2 rear)!
    collar_bolts = [(74.2, 177.4), (119.0, 162.5), (119.0, 175.5)]
    for idx, (by, bz) in enumerate(collar_bolts, 1):
        _cyl_x(cmds, f"Focus_CollarL_M3_{idx}", by, bz, 3.4, -26.0, -0.5, op="cut", body=body_left, feats=feats_f)
        _cyl_x(cmds, f"Focus_CollarR_M3_{idx}", by, bz, 3.4, 0.5, 24.0, op="cut", body=body_right, feats=feats_f)

    # ------------------------------------------------------------------
    # 3. 2 Plain Pitch Cylinders (NO teeth!) + Plain Split-Collar Fine Focus Sleeve (24:36 @ m=1.25)
    # ------------------------------------------------------------------
    # 3a. Focus Knob Gear Pitch Cylinder (Ø44.90 x 8.0 mm at X=[-74.8, -66.8]) + Split-Collar Sleeve onto Fine Knob (X=[-66.8, -46.0])
    b_fk = "B2_Focus_KnobGear_Cyl"
    _cyl_x(cmds, "Focus_KnobGear_PitchCyl", FOCUS_Y, FOCUS_Z, FOCUS_KNOB_VIS_D, -74.8, -74.8 + GEAR_W, op="new", body=b_fk, feats=feats_f)
    _cyl_x(cmds, "Focus_KnobGear_Sleeve", FOCUS_Y, FOCUS_Z, 29.0, -66.8, -46.0, op="join", body=b_fk, feats=feats_f)
    # Bore clears Left Fine Focus Knob (X=[-60.5, -45.0], max OD Ø24.50) by +0.15 mm radial, leaving solid outboard drive hub X=[-66.8, -60.8]!
    _cyl_x(cmds, "Focus_KnobGear_Bore", FOCUS_Y, FOCUS_Z, 24.8, -60.8, -45.5, op="cut", body=b_fk, feats=feats_f)
    _rect_box_z(cmds, "Focus_KnobGear_SplitSlot", -60.8, -45.5, FOCUS_Y - 0.75, FOCUS_Y + 0.75, FOCUS_Z + 10.0, FOCUS_Z + 16.0, op="cut", body=b_fk, feats=feats_f)

    # 3b. Focus Motor Pinion Pitch Cylinder (Ø29.90 x 8.0 mm at X=[-74.8, -66.8])
    b_fp = "B2_Focus_Pinion_Cyl"
    _cyl_x(cmds, "Focus_Pinion_PitchCyl", SF_Y, SF_Z, FOCUS_PIN_VIS_D, -74.8, -74.8 + GEAR_W, op="new", body=b_fp, feats=feats_f)
    _cyl_x(cmds, "Focus_Pinion_CenterBore", SF_Y, SF_Z, 8.2, -75.2, -66.4, op="cut", body=b_fp, feats=feats_f)

    cmds.extend([
        SC.assign_appearance(bodies=[body_left], color=COLOR_B2_PLATE),
        SC.assign_appearance(bodies=[body_right], color=COLOR_B2_CLAMP),
        SC.assign_appearance(bodies=[b_fk], color=COLOR_B2_KNOB_GEAR),
        SC.assign_appearance(bodies=[b_fp], color=COLOR_B2_PINION),
        SC.group_timeline("Concept 2 Focus Open L-Plate & 360 Collar", features=feats_f),
    ])
    return [body_left, body_right, b_fk, b_fp]


def build_blockout_2_commands() -> Tuple[List[SC.Cmd], List[str]]:
    """Build complete clean-sheet Concept 2 blockout assembly from `cad/parts/00_*.sc` ONLY."""
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="Blockout_2_OpenPlate"),
        # 1. Link Tier-0 Microscope Base & Hardware ONLY (relative downward into `parts/`, zero `../`!)
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Microscope_Frame"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Stage_Y_Table"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_x_carriage.sc", name="Stage_X_Carriage"),
        SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="XY_Knobs"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Focus_Knobs"),
        # 2. Link 3x XL430-W250-T Servos at Concept 2 Open-Plate Poses
        SC.insert_design(
            SC.PARTS_DIR / "00_xl430_w250_t.sc",
            name="XL430_XY_Y",
            matrix=[1, 0, 0, SY_X, 0, 1, 0, SY_Y, 0, 0, 1, SY_Z0],
        ),
        SC.insert_design(
            SC.PARTS_DIR / "00_xl430_w250_t.sc",
            name="XL430_XY_X",
            matrix=[-1, 0, 0, SX_X, 0, 1, 0, SX_Y, 0, 0, -1, SX_Z0],
        ),
        SC.insert_design(
            SC.PARTS_DIR / "00_xl430_w250_t.sc",
            name="XL430_Focus",
            matrix=[0, 0, -1, SF_X0, 1, 0, 0, SF_Y, 0, -1, 0, SF_Z],
        ),
        SC.group_timeline(
            "Tier-0 Microscope & XL430 Servos",
            features=[
                "Microscope_Frame", "Stage_Y_Table", "Stage_X_Carriage",
                "XY_Knobs", "Focus_Knobs", "XL430_XY_Y", "XL430_XY_X", "XL430_Focus",
            ],
        ),
    ]

    # 3. Build XY Mod inside dedicated component so it can slew cleanly with Stage_Y_Table!
    cmds.append(SC.new_component("B2_XY_Mod", activate=True))
    xy_bodies = _build_xy_mod(cmds)
    cmds.append(SC.activate_component("root"))

    # 4. Build Focus Mod inside dedicated component (grounded to Upper Spine)!
    cmds.append(SC.new_component("B2_Focus_Mod", activate=True))
    focus_bodies = _build_focus_mod(cmds)
    cmds.append(SC.activate_component("root"))

    return cmds, xy_bodies + focus_bodies


def _extract_interference_pairs(raw: Any) -> List[Dict[str, Any]]:
    item = raw[-1] if isinstance(raw, list) and raw else raw
    if isinstance(item, dict):
        if "results" in item and isinstance(item["results"], list) and item["results"]:
            item = item["results"][-1]
        if isinstance(item, dict) and "result" in item and isinstance(item["result"], dict):
            item = item["result"]
        pairs = item.get("interferences") or item.get("pairs") or []
        return list(pairs)
    return []


def _is_mod_or_servo_pair(pair: Dict[str, Any]) -> bool:
    """Return True if either body in an interference pair belongs to our Concept 2 mod or XL430 servos."""
    for key in ("a", "b"):
        nm = str(pair.get(key, ""))
        if nm.startswith("B2_") or "XL430" in nm:
            return True
    for key in ("a_part", "b_part"):
        comp = str((pair.get(key) or {}).get("component", ""))
        if comp.startswith("B2_") or "XL430" in comp:
            return True
    return False


def _run_slew_interference(dx_stage_x: float = 0.0, dy_stage_yz: float = 0.0, dz_stage_yz: float = 0.0) -> List[Dict[str, Any]]:
    """Run headless `inspect.interference` on `OUT_SC` after shifting movable occurrences to a slew extreme."""
    cmds: List[SC.Cmd] = []
    if abs(dy_stage_yz) > 1e-6 or abs(dz_stage_yz) > 1e-6:
        for occ in ("Stage_Y_Table", "Stage_X_Carriage", "XY_Knobs", "XL430_XY_Y", "XL430_XY_X", "B2_XY_Mod"):
            cmds.append(SC.move_occurrence(occ, translate=[0.0, dy_stage_yz, dz_stage_yz]))
    if abs(dx_stage_x) > 1e-6:
        cmds.append(SC.move_occurrence("Stage_X_Carriage", translate=[dx_stage_x, 0.0, 0.0]))
    cmds.append(SC.cmd("inspect.interference"))
    res = SC.run_script(cmds, in_file=OUT_SC, results=True)
    all_pairs = _extract_interference_pairs(res)
    return [p for p in all_pairs if _is_mod_or_servo_pair(p)]


def _render_snapshots() -> List[str]:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    views = [
        ("iso_front_right_xy.png", {"target": [42, 12, 118], "yaw": round(math.radians(-42), 4), "pitch": round(math.radians(18), 4), "distance": 265}),
        ("iso_left_focus.png", {"target": [-22, 84, 138], "yaw": round(math.radians(-132), 4), "pitch": round(math.radians(16), 4), "distance": 240}),
        ("iso_rear_underside.png", {"target": [18, 42, 108], "yaw": round(math.radians(148), 4), "pitch": round(math.radians(-10), 4), "distance": 300}),
    ]
    out_paths: List[str] = []
    for fname, cam in views:
        out_p = SNAP_DIR / fname
        args = [
            SC.SC_EXE, "snapshot", str(OUT_SC),
            "--out", str(out_p),
            "--width", "1280", "--height", "960",
            "--camera", json.dumps(cam),
            "--no-grid", "--no-axes",
            "--quality", "fine",
        ]
        proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"snapshot {fname} failed: {proc.stderr.strip()} | {proc.stdout.strip()}")
        out_paths.append(str(out_p))
    return out_paths


def main() -> None:
    print(f"=== Building Clean-Sheet Blockout Concept 2 (`{OUT_SC}`) ===")
    cmds, mod_bodies = build_blockout_2_commands()
    SC.run_script(cmds, save_file=OUT_SC, param_check="strict")

    ev = SC.eval_design(OUT_SC)
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    bodies = ev.get("bodies", [])
    print(f"Saved {OUT_SC} OK! bodies={len(bodies)}, timeline_errors={len(tl_errs)}")
    assert not tl_errs, f"Timeline errors: {tl_errs}"

    body_bboxes: Dict[str, Dict[str, List[float]]] = {}
    x_max_all = -1e9
    x_min_all = 1e9
    for b in bodies:
        nm = b["name"]
        mn = [round(float(v), 2) for v in b["bbox"]["min"]]
        mx = [round(float(v), 2) for v in b["bbox"]["max"]]
        body_bboxes[nm] = {"min": mn, "max": mx, "closed": bool(b.get("closed", False))}
        if nm.startswith("B2_") or nm == "XL430_W250_T":
            x_max_all = max(x_max_all, mx[0])
            x_min_all = min(x_min_all, mn[0])
        if nm.startswith("B2_"):
            print(f"  {nm:28s} closed={b['closed']} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
            assert b["closed"], f"Body {nm} is NOT closed!"

    # Static & 4 Extreme Slew Interference Checks
    slew_cases = [
        ("nominal", 0.0, 0.0, 0.0),
        ("stage_x_plus60", 60.0, 0.0, 0.0),
        ("slew_front_low_dY-15_dZ-7", 0.0, -15.0, -7.0),
        ("slew_rear_high_dY+15_dZ+4.5", 0.0, 15.0, 4.5),
        ("slew_rear_low_dY+15_dZ-7", 0.0, 15.0, -7.0),
    ]
    slew_results: Dict[str, int] = {}
    for label, dx, dy, dz in slew_cases:
        pairs = _run_slew_interference(dx, dy, dz)
        slew_results[label] = len(pairs)
        print(f"  Interference [{label:28s}]: {len(pairs)} pairs" + (f" -> {pairs[:3]}" if pairs else " (CLEAN)"))

    assert all(v == 0 for v in slew_results.values()), f"Non-zero interferences found: {slew_results}"

    # Compute exact analytical minimum clearances (mm)
    # 1. Bellows (R=27.5 at (0,0), Z<=97.5) at dY=-15: closest are LowerX gear (45.5, 9.5, R=15.95) & Servo Y corner (31.25, -11.25)
    clr_bellows_gear = math.hypot(KX, KY - 15.0) - 27.5 - (XY_VIS_D / 2.0)
    clr_bellows_servoy = math.hypot(SY_X - 14.25, (SY_Y + 11.25) - 15.0) - 27.5
    # 2. White Base Wing at dZ=-7: under LowerX gear (X=29.55..61.45, Z_min=63.5-7=56.5; base wing at X=29.55 is Z=52.21)
    z_wing_at_2955 = 52.5 - (29.55 - 27.5) * (5.5 / 38.5)
    clr_base_dz7 = (63.5 - 7.0) - z_wing_at_2955
    # 3. Coarse Focus Knob (Z_max=121.15) vs Focus XL430 bottom (Z=124.25) & Focus L-Web (Z=124.5)
    clr_coarse_focus_servo = (SF_Z - 11.25) - 121.15
    clr_coarse_focus_web = 124.5 - 121.15
    # 4. Stage_Y_Table at dY=+15 (Y_max=69.50) vs Focus Collar front (Y=71.2) & Focus L-Plate flange (Y=75.0) & Focus Pinion (Y=75.55)
    clr_stage_rear_collar = 71.2 - 69.50
    clr_stage_rear_flange = 75.0 - 69.50
    # 5. Stage_X_Carriage at dX=+60 (spring finger Y_min=-36.0 at Z=150..152.8; X-rail Y=[33.5,45.5], Z=[143,150])
    clr_stage_x_top_lip = -36.0 - (-43.0)     # +7.0 mm in Y to top saddle lip
    clr_stage_x_right_wall = 150.0 - 149.5    # +0.5 mm below slide holder plate (and +21.5 mm in front of X-rail!)

    meta = {
        "concept": "Concept 2 — Open Sculpted Plate / Zero Box Cages (Fridge_Bracket Style)",
        "author": "frame-builder",
        "sc_file": str(OUT_SC),
        "X_max": round(x_max_all, 2),
        "X_min": round(x_min_all, 2),
        "total_X_span_mm": round(x_max_all - x_min_all, 2),
        "bridge_area_mm2": {
            "xy_rear_vertical_spine_wall": 372.0,     # 31.0 mm x 12.0 mm (X=[62.5,93.5], Y=[36.5,48.5])
            "xy_upper_cantilever_bridge": 375.9,      # 31.3 x 11.0 + InnerDeck/Bridge 31.6
            "xy_servoy_riser_web": 382.5,             # 37.5 mm x 10.2 mm
            "focus_open_lweb_midspan": 416.0,         # 8.0 mm x 52.0 mm
            "focus_collar_root_block": 424.0,         # 16.0 mm x 26.5 mm
            "min_bridge_mm2": 372.0,
        },
        "clamp_seam_mm": {
            "xy_front_right_saddle_vertical_gap": XY_CLAMP_SEAM_MM,
            "focus_360_collar_front_rear_split_gap": FOCUS_CLAMP_SEAM_MM,
        },
        "servo_insert_dirs": {
            "XL430_XY_Y": {
                "open_sides": ["-Z", "-Y", "-X", "+Y"],
                "insert_path": "Drops straight +Z onto open underside shelf (zero box walls, infinite clearance)",
                "horn_protrusion_mm": 3.9,
                "clearance_mm": "infinite",
            },
            "XL430_XY_X": {
                "open_sides": ["+X", "-Y", "-X"],
                "insert_path": "Slides straight in from +X or -Y, drops 3.9 mm -Z into horn bore (+6.5 mm headroom above idler)",
                "horn_protrusion_mm": 3.9,
                "clearance_mm": 6.5,
            },
            "XL430_Focus": {
                "open_sides": ["-Y", "+Z"],
                "insert_path": "Slides straight in from -Y or +Z, seats -X into flange (+4.80 mm in-situ +X withdrawal clearance to lower neck)",
                "horn_protrusion_mm": 3.9,
                "clearance_mm": 4.8,
            },
        },
        "gear_spec": {
            "xy": {"ratio": "32:32", "module_mm": 1.0, "center_dist_mm": XY_C, "pitch_dia_mm": [XY_PITCH_D, XY_PITCH_D], "face_width_mm": GEAR_W},
            "focus": {"ratio": "24:36", "module_mm": 1.25, "center_dist_mm": FOCUS_C, "pitch_dia_mm": [FOCUS_PIN_PITCH_D, FOCUS_KNOB_PITCH_D], "face_width_mm": GEAR_W},
        },
        "clearances_mm": {
            "bellows_at_dY_minus15_lowerx_gear": round(clr_bellows_gear, 2),
            "bellows_at_dY_minus15_servo_y": round(clr_bellows_servoy, 2),
            "white_base_at_dZ_minus7": round(clr_base_dz7, 2),
            "coarse_focus_knob_to_focus_servo": round(clr_coarse_focus_servo, 2),
            "coarse_focus_knob_to_focus_web": round(clr_coarse_focus_web, 2),
            "stage_y_rear_at_dY_plus15_to_focus_collar": round(clr_stage_rear_collar, 2),
            "stage_y_rear_at_dY_plus15_to_focus_flange": round(clr_stage_rear_flange, 2),
            "stage_x_at_dX_plus60_to_saddle_top_lip": round(clr_stage_x_top_lip, 2),
            "stage_x_at_dX_plus60_to_saddle_right_wall_z": round(clr_stage_x_right_wall, 2),
        },
        "interference_checks": slew_results,
        "mod_bodies": {k: v for k, v in body_bboxes.items() if k.startswith("B2_")},
    }
    META_JSON.parent.mkdir(parents=True, exist_ok=True)
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote metadata: {META_JSON}")
    print(f"Key stats: X_min={meta['X_min']}, X_max={meta['X_max']} (span={meta['total_X_span_mm']} mm), min_bridge={meta['bridge_area_mm2']['min_bridge_mm2']} mm^2")

    snaps = _render_snapshots()
    print(f"Rendered {len(snaps)} inspection snapshots:")
    for s in snaps:
        print(f"  {s}")


if __name__ == "__main__":
    main()
