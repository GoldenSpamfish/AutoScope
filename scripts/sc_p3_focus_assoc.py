"""Pass 3/4 Associative Top-Down Focus Sub-Assembly (`scripts/sc_p3_focus_assoc.py`).

Exports `build_focus_mod_commands() -> List[SC.Cmd]` for stitching into the single
top-down editable SolidCraft master file (`cad/microscope_motorized_master.sc`), creating:
  1. `P2_Focus_OpenLPlate_Left`  (Forest/Teal-Slate `[42, 108, 102]`)
  2. `P2_Focus_Collar_Right`     (Sage `[68, 140, 130]`)

Key Engineering & Sketch-Hygiene Standards:
  - 100% Clean Visible-Dimensioned Projected-Edge Sketches (ALL 15 Focus Sketches):
      * ZERO non-origin/non-projected `fixed: true` points (`0` padlocks, `0` expression-pinned coords!).
      * ZERO under-constrained sketches (`15/15` `dof == 0`, 100% black!).
      * ZERO world-origin dimensions (`0` origin-anchored dims — EVERY dimension is measured
        directly from live projected parent edges/circles of `Microscope_Frame`, `XL430_Focus`,
        and mating Collar/L-Web/Flange faces via `sketch.project(..., construction=True, projection_link=True)`!).
      * Does NOT re-add shared top-level parameters (`base_spine_width`, `print_clearance`,
        `clamp_seam_gap`, `m3_hole_dia`, `m3_tap_dia` already exist in the master skeleton).
      * Ends cleanly with `component.activate(0)`.
  - TRUE Top-Down Associativity (Gate 6):
      * Bed planes (`Focus_BedTop_Plane`, `CollarR_BedTop_Plane`) offset `+28.5 mm` from live
        `Microscope_Frame` `Z=155.0` shoulder (`index=1`).
      * Left & Right 360° Spine Collar sketches project live `Microscope_Frame` spine walls;
        `Focus_OpenLWeb_10_5mm_Sk` projects live Collar & `XL430_Focus` front case;
        `Servo_HornBore_Sk` & `ServoM25_All_Sk` project live `XL430_Focus` horn circle;
        `CBoreM3_All_Sk` attaches to live outer `+X` face and projects live `ClearM3` holes!
  - Onshape `Lighten` CNC Pocketing Standard:
      * Single unified `LightenPocket_All_Sk` directly on rear `+Y=118.00` face showing visible
        `4.80 mm` perimeter walls + `4.20 mm` constant-width `46.5°` diagonal Warren truss rib
        (`3.0 mm` deep, `7.50 mm` solid floor, `R2.6` corners, `R1.5` floor fillet, `0.5 mm` rim chamfer, `0%` overhang!).
      * `P2_Focus_Collar_Right` outer `+X` face kept CLEAN & SOLID (zero gimmicky mini-triangles!).
  - Zero Upgraded-DFM Defects (`CRIT=0 FAIL=0 WARN=0` in BOTH auto-orientation AND `--bed-normal 0,0,1`):
      * Matched `R2.0 mm` rear collar corners & `R2.5 mm` outer flange corners (`C5 Mating: 0`).
      * Rolling interior fillets + continuous `tangent_chain=True` `0.5 mm` exterior chamfers
        (including continuous `Z=183.5` anti-elephant's-foot chamfer on `P2_Focus_Collar_Right`).

Run standalone verification:
  C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_p3_focus_assoc
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import scripts.sc_helpers as SC

BODY_LEFT = "P2_Focus_OpenLPlate_Left"
BODY_RIGHT = "P2_Focus_Collar_Right"

COLOR_PLATE = [42, 108, 102]   # Forest / Teal-Slate
COLOR_CLAMP = [68, 140, 130]   # Lighter Sage accent so 2.20 mm split seam pops

META_JSON = SC.REPO_ROOT / "scans" / "analysis" / "p3_focus_meta.json"
DFM_DIR = SC.REPO_ROOT / "scans" / "analysis" / "p3_focus_dfm"
FEA_LOADCASE_JSON = SC.REPO_ROOT / "scans" / "analysis" / "p2_fea_focus_loadcase.json"

# Nominal Reference Geometry (matching master skeleton at `base_spine_width=34 mm`)
FOCUS_Y, FOCUS_Z = 90.5, 98.0
FOCUS_C = 37.5
SF_X0 = -45.80
SF_Y, SF_Z = FOCUS_Y, FOCUS_Z + FOCUS_C  # (90.5, 135.5)
XL430_FOCUS_MATRIX = [0.0, 0.0, -1.0, SF_X0, 1.0, 0.0, 0.0, SF_Y, 0.0, -1.0, 0.0, SF_Z]

SPINE_X_HALF = 17.00
SPINE_Y_FRONT = 77.35
SPINE_Y_REAR = 115.85
PRINT_CLEAR = 0.25

IN_X = SPINE_X_HALF + PRINT_CLEAR     # 17.25
IN_YF = SPINE_Y_FRONT - PRINT_CLEAR   # 77.10
IN_YR = SPINE_Y_REAR + PRINT_CLEAR    # 116.10

SEAM_HALF = 1.10
Z_SHOULDER = 155.00
Z_BOT_COLLAR = 155.50
Z_TOP_BED = 183.50
Z_ARCH_BOT = 172.50
Z_HOOD_BOT = 174.50                   # 9.00 mm bed-coplanar Top Hood (+2.00 mm above Arch, +2.35 mm clear of XL430!)
Z_RAMP_TOP = 170.00                   # 1.10 mm below R1.4 Z-stop fillet (Z=171.10) -> >= 2x chamfer land!
Z_ARCH_BEVEL = 167.20                 # 44.0° self-supporting ramp Y=67.80 -> 70.50 (+0.40 mm above StageX thumbscrew!)

Y_FRONT_ARCH = 67.80
Y_FRONT_CHEEK = 70.50
Y_REAR_OUT = 125.30
X_LEFT_WALL = 5.75                    # Left collar side wall thickness -> X=-23.00 nominal
X_RIGHT_WALL = 7.75                   # Right collar flank thickness -> X=+25.00 nominal
X_LEFT_COLLAR = -(IN_X + X_LEFT_WALL) # -23.00 nominal
X_RIGHT_COLLAR = IN_X + X_RIGHT_WALL  # +25.00 nominal
X_ZSTOP_CHEEK = 5.50

Y_WEB_FRONT = 107.50
Y_WEB_REAR = 118.00
X_FLANGE_OUT = -66.50
X_FLANGE_IN = -62.90
Y_FLANGE_FRONT = 70.50
Y_FRONT_RIB_IN = 74.30
X_FRONT_RIB_BOT = -54.00
X_FRONT_RIB_TOP = -44.00
Z_FLANGE_BOT = 123.50
X_LWEB_STEP = -31.00

COLLAR_BOLTS = [
    {"id": "focus_collar_front", "y": 73.30, "z": 178.00, "desc": "Front arch M3x35 direct-tap clamp bolt"},
    {"id": "focus_collar_rear_low", "y": 119.85, "z": 162.00, "desc": "Rear lower M3x35 direct-tap clamp bolt"},
    {"id": "focus_collar_rear_high", "y": 119.85, "z": 176.50, "desc": "Rear upper M3x35 direct-tap clamp bolt"},
]
M3_CB_DIA = 6.20
M3_CB_DEPTH = 3.50
M3_TAP_DEPTH = 12.40
M3_TAP_END_X = -13.50

SERVO_BOLTS = [
    {"id": "focus_servo_low_front", "y": SF_Y - 11.0, "z": SF_Z - 8.0, "desc": "Lower-front flush CSK M2.5x8 servo bolt"},
    {"id": "focus_servo_low_rear", "y": SF_Y + 11.0, "z": SF_Z - 8.0, "desc": "Lower-rear flush CSK M2.5x8 servo bolt"},
    {"id": "focus_servo_high_front", "y": SF_Y - 11.0, "z": SF_Z + 32.0, "desc": "Upper-front flush CSK M2.5x8 servo bolt"},
    {"id": "focus_servo_high_rear", "y": SF_Y + 11.0, "z": SF_Z + 32.0, "desc": "Upper-rear flush CSK M2.5x8 servo bolt"},
]

# Verified Live Parent Face & Edge Picks (`Microscope_Frame` & `XL430_Focus`)
FRAME_SHOULDER_FACE = {"face": [4.625, 71.716, 155.0], "body": "Microscope_Frame", "index": 1}
FRAME_SPINE_LEFT_EDGE = {"edge": [-17.0, 96.175, 155.0], "body": "Microscope_Frame"}
FRAME_SPINE_RIGHT_EDGE = {"edge": [17.0, 96.175, 155.0], "body": "Microscope_Frame"}
FRAME_SPINE_FRONT_EDGE = {"edge": [0.0, 77.35, 155.0], "body": "Microscope_Frame"}
FRAME_SPINE_REAR_FACE = {"face": [0.0, 115.85, 184.269], "body": "Microscope_Frame", "index": 19}
XL430_FRONT_CASE_FACE = {"face": [-62.8, 90.127, 157.467], "body": "XL430_W250_T (3)", "index": 64}
XL430_HORN_FACE = {"face": [-66.7, 88.434, 136.695], "body": "XL430_W250_T (3)", "index": 258}

# Deterministic Continuous Exterior Chamfer Seed Picks (`tangent_chain=True`, `0.5 mm`)
LEFT_EXT_CHAMFER_SEEDS: List[List[float]] = [
    [-66.5, 94.25, 123.5],   # Chains around R2.5 flange corners -> FrontRib + Rear L-Web 45° sweep + CollarRear R2.0!
    [-62.9, 90.6, 123.5],    # Chains around R1.6 FrontRib + R2.2 LWebFront -> inner 45° sweep + Left Collar Z=155.5!
    [-17.25, 96.6, 155.5],   # Chains around BOTH R2.25 inner spine pocket bottom arcs!
    [-1.1, 120.7, 155.5],    # Rear split seam bottom
    [-5.5, 73.8, 155.5],     # Front cheek Z-stop bottom
    [-14.25, 70.5, 155.5],   # Front cheek lower edge
    [-1.1, 125.3, 169.5],    # Rear split seam outer vertical
    [-1.1, 116.1, 169.5],    # Rear split seam inner vertical
    [-1.1, 67.8, 178.0],     # Front arch split seam outer vertical
    [-1.1, 77.1, 178.0],     # Front arch split seam inner vertical
    [-1.1, 72.45, 172.5],    # Front arch split seam underside
    [-2.5, 77.1, 172.5],     # Chains around R1.4 Z-stop inner fillet -> [-5.5, 77.1, 163.4]!
    [-2.5, 67.8, 172.5],     # Chains around R1.4 Z-stop front fillet -> vertical apron!
    [-5.5, 69.15, 168.60],   # Z-stop side of 44° arch ramp
    [-5.5, 70.5, 161.35],    # Front cheek Z-stop outer vertical
    [-23.0, 70.5, 161.35],   # Left collar front-cheek vertical
    [-23.0, 69.15, 168.60],  # Left collar 44° arch ramp side (apron vertical chained automatically via L_outer!)
]
RIGHT_EXT_CHAMFER_HORIZ_SEEDS: List[List[float]] = [
    [25.0, 97.9, 155.5],     # Bottom: chains around R2.0 rear-right bottom corner -> [12.05, 125.3, 155.5]!
    [14.25, 70.5, 155.5],    # Bottom: front cheek lower edge
    [17.25, 96.6, 155.5],    # Bottom: chains around BOTH R2.25 inner spine pocket bottom arcs!
    [5.5, 73.8, 155.5],      # Bottom: front cheek Z-stop bottom
    [1.1, 120.7, 155.5],     # Bottom: rear split seam bottom
    [1.1, 72.45, 172.5],     # Arch: front arch split seam underside
    [2.5, 77.1, 172.5],      # Arch: chains around R1.4 Z-stop inner fillet -> [5.5, 77.1, 163.4]!
    [2.5, 67.8, 172.5],      # Arch: chains around R1.4 Z-stop front fillet -> vertical apron!
    [25.0, 96.5, 183.5],     # Top anti-elephant's-foot chamfer: chains around R2.0 rear-right top corner!
    [13.0, 67.8, 183.5],     # Top: front arch outer top edge
    [17.25, 96.6, 183.5],    # Top: chains around BOTH R2.25 inner spine pocket top arcs!
    [1.1, 72.45, 183.5],     # Top: front arch split seam top edge
    [1.1, 120.7, 183.5],     # Top: rear arm split seam top edge
]
RIGHT_EXT_CHAMFER_VERT_SEEDS: List[List[float]] = [
    [1.1, 125.3, 169.5],     # Rear split seam outer vertical
    [1.1, 116.1, 169.5],     # Rear split seam inner vertical
    [1.1, 67.8, 178.0],      # Front arch split seam outer vertical
    [1.1, 77.1, 178.0],      # Front arch split seam inner vertical
    [5.5, 69.15, 168.60],    # Z-stop side of 44° arch ramp
    [5.5, 70.5, 161.35],     # Front cheek Z-stop outer vertical
    [25.0, 70.5, 161.35],    # Right collar front-cheek outer vertical
    [25.0, 69.15, 168.60],   # Right collar 44° arch ramp outer edge
    [25.0, 67.8, 178.0],     # Right collar front-arch outer vertical (Z=[170.0, 183.5]!)
]


def _hv(line_id: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", line=line_id, mode=mode)


def _hv_pts(p1: str, p2: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", points=[p1, p2], mode=mode)


def _collinear(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.collinear", a=a, b=b)


def _coincident(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.coincident", a=a, b=b)


def _parallel(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.parallel", a=a, b=b)


def _concentric(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.concentric", a=a, b=b)


def _equal(curves: Sequence[str]) -> SC.Cmd:
    return SC.cmd("sketch.constraint.equal", curves=list(curves))


def _dim(entities: Sequence[Any], value: str, dim_type: str = "distance") -> SC.Cmd:
    return SC.cmd("sketch.dimension", entities=list(entities), type=dim_type, value=value)


def _fillet(
    edges: Sequence[Any],
    radius: float,
    *,
    body: str,
    tangent_chain: bool = True,
    corner: str = "rolling",
    name: str,
) -> SC.Cmd:
    return SC.cmd(
        "solid.fillet",
        edges=list(edges),
        radius=f"{radius:.4f} mm",
        body=body,
        tangent_chain=tangent_chain,
        corner=corner,
        fit="exact",
        name=name,
    )


# ==============================================================================
# PART 1: `P2_Focus_OpenLPlate_Left` (10 Clean 0-DOF Projected-Edge Sketches)
# ==============================================================================

def _build_left_component_commands(
    *,
    chamfer_seeds: Optional[Sequence[Sequence[float]]] = None,
) -> List[SC.Cmd]:
    seeds = LEFT_EXT_CHAMFER_SEEDS if chamfer_seeds is None else list(chamfer_seeds)
    cmds: List[SC.Cmd] = [
        SC.cmd("component.create", name=BODY_LEFT, parent=0, grounded=False, activate=True),
    ]

    # ------------------------------------------------------------------
    # Folder 1: Associative Reference Planes (Anchored to live Microscope_Frame!)
    # ------------------------------------------------------------------
    f_planes = ["Focus_BedTop_Plane", "Focus_LWebFront_Plane", "Left_Seam_Plane"]
    cmds.append(SC.cmd(
        "construct.plane.offset",
        base=FRAME_SHOULDER_FACE,
        offset="28.5 mm",
        name="Focus_BedTop_Plane",
    ))
    cmds.append(SC.cmd(
        "construct.plane.offset",
        base=FRAME_SPINE_REAR_FACE,
        offset=f"{Y_WEB_FRONT - SPINE_Y_REAR:.2f} mm",
        name="Focus_LWebFront_Plane",
    ))
    cmds.append(SC.cmd(
        "construct.plane.offset",
        base="YZ",
        offset="-clamp_seam_gap / 2 + 0.2 mm",
        name="Left_Seam_Plane",
    ))
    cmds.append(SC.group_timeline("Focus Left Reference Planes", features=f_planes))

    # ------------------------------------------------------------------
    # Folder 2: 360° Upper-Spine Collar Left Half (Live `sketch.project` -> `0` origin dims!)
    # ------------------------------------------------------------------
    f_collar: List[str] = []

    # 2a. Collar Main C-Profile (Z=[155.50, 183.50]): anchored to projected Spine Left/Front/Rear + Spine Midpoint!
    cmds.extend([
        SC.cmd("sketch.create", plane="Focus_BedTop_Plane", name="CollarL_MainC_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[FRAME_SPINE_LEFT_EDGE, FRAME_SPINE_FRONT_EDGE, FRAME_SPINE_REAR_FACE],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [X_LEFT_COLLAR, Y_FRONT_CHEEK],   # e0 -> [-5.5, 70.5] (horiz)
                [-X_ZSTOP_CHEEK, Y_FRONT_CHEEK],  # e1 -> [-5.5, 77.1] (vert)
                [-X_ZSTOP_CHEEK, IN_YF],          # e2 -> [-17.25, 77.1] (horiz)
                [-IN_X, IN_YF],                   # e3 -> [-17.25, 116.1] (vert)
                [-IN_X, IN_YR],                   # e4 -> [-1.1, 116.1] (horiz)
                [-SEAM_HALF, IN_YR],              # e5 -> [-1.1, 125.3] (vert)
                [-SEAM_HALF, Y_REAR_OUT],         # e6 -> [-23.0, 125.3] (horiz)
                [X_LEFT_COLLAR, Y_REAR_OUT],      # e7 -> [-23.0, 70.5] (vert)
            ],
            closed=True,
            infer=False,
            ids=["e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7"],
        ),
        *[_hv(eid, "horizontal") for eid in ("e0", "e2", "e4", "e6")],
        *[_hv(eid, "vertical") for eid in ("e1", "e3", "e5", "e7")],
        _dim(["e3", "l1"], "print_clearance"),
        _dim(["e7", "e3"], f"{X_LEFT_WALL:.2f} mm"),
        _dim(["e2", "l2"], "print_clearance"),
        _dim(["e0", "e2"], "6.6 mm"),
        _dim(["l3", "e4"], "print_clearance"),
        _dim(["e4", "e6"], "9.2 mm"),
        # Seam & Z-stop cheek dimensioned from projected Spine Front midpoint `mid:l2` (ZERO origin dims!)
        _dim(["mid:l2", "e5.start"], "clamp_seam_gap / 2", "horizontal"),
        _dim(["mid:l2", "e1.start"], f"{X_ZSTOP_CHEEK:.2f} mm", "horizontal"),
        SC.cmd("sketch.fillet", points=["e2.end", "e3.end"], radius="2.25 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{Z_TOP_BED - Z_BOT_COLLAR:.4f} mm",
            direction="negative",
            operation="new",
            body_name=BODY_LEFT,
            name="CollarL_MainC_Ext",
        ),
    ])
    f_collar.extend(["CollarL_MainC_Sk", "CollarL_MainC_Ext"])

    # 2b. Front Arch Upper Clamping Arm (Z=[172.50, 183.50], Y=[67.80, 77.10])
    cmds.extend([
        SC.cmd("sketch.create", plane="Focus_BedTop_Plane", name="CollarL_FrontArch_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[FRAME_SPINE_LEFT_EDGE, FRAME_SPINE_FRONT_EDGE],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [X_LEFT_COLLAR, Y_FRONT_ARCH],    # a0 -> [-1.1, 67.8] (horiz)
                [-SEAM_HALF, Y_FRONT_ARCH],       # a1 -> [-1.1, 77.1] (vert)
                [-SEAM_HALF, IN_YF],              # a2 -> [-17.25, 77.1] (horiz)
                [-IN_X, IN_YF],                   # a3 -> [-17.25, 80.1] (vert)
                [-IN_X, IN_YF + 3.0],             # a4 -> [-23.0, 80.1] (horiz)
                [X_LEFT_COLLAR, IN_YF + 3.0],     # a5 -> [-23.0, 67.8] (vert)
            ],
            closed=True,
            infer=False,
            ids=["a0", "a1", "a2", "a3", "a4", "a5"],
        ),
        *[_hv(aid, "horizontal") for aid in ("a0", "a2", "a4")],
        *[_hv(aid, "vertical") for aid in ("a1", "a3", "a5")],
        _dim(["a3", "l1"], "print_clearance"),
        _dim(["a5", "a3"], f"{X_LEFT_WALL:.2f} mm"),
        _dim(["a2", "l2"], "print_clearance"),
        _dim(["a0", "a2"], "9.3 mm"),
        _dim(["a2", "a4"], "3.0 mm"),
        _dim(["mid:l2", "a1.start"], "clamp_seam_gap / 2", "horizontal"),
        SC.cmd("sketch.fillet", point="a2.end", radius="2.25 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{Z_TOP_BED - Z_ARCH_BOT:.4f} mm",
            direction="negative",
            operation="join",
            targets=[BODY_LEFT],
            name="CollarL_FrontArch_Ext",
        ),
    ])
    f_collar.extend(["CollarL_FrontArch_Sk", "CollarL_FrontArch_Ext"])

    # 2c. Vertical Apron (Z=[170.00, 172.50]) + 44.0° Transition Ramp (Z=[167.20, 170.00]):
    #     Directly on live +X inner Z-stop face of `CollarL_MainC_Ext` (`x_dir=+Y, y_dir=+Z, normal=+X`)!
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [-X_ZSTOP_CHEEK, 73.8, 164.0]},
            activate_part=False,
            project_edges=False,
            name="CollarL_ArchRamp45_Sk",
        ),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [-SEAM_HALF, Y_FRONT_ARCH, 178.0], "body": BODY_LEFT},          # l1: vertical Y=67.80
                {"edge": [-SEAM_HALF, 72.45, Z_ARCH_BOT], "body": BODY_LEFT},            # l2: horizontal Z=172.50
                {"edge": [-X_ZSTOP_CHEEK, Y_FRONT_CHEEK, 164.0], "body": BODY_LEFT},     # l3: vertical Y=70.50
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [Y_FRONT_ARCH, Z_ARCH_BOT],          # r0 -> [71.0, 172.5] (horiz on l2)
                [Y_FRONT_CHEEK + 0.5, Z_ARCH_BOT],   # r1 -> [71.0, 167.2] (vert)
                [Y_FRONT_CHEEK + 0.5, Z_ARCH_BEVEL], # r2 -> [70.5, 167.2] (horiz)
                [Y_FRONT_CHEEK, Z_ARCH_BEVEL],       # r3 -> [67.8, 170.0] (44° ramp)
                [Y_FRONT_ARCH, Z_RAMP_TOP],          # r4 -> [67.8, 172.5] (vert on l1)
            ],
            closed=True,
            infer=False,
            ids=["r0", "r1", "r2", "r3", "r4"],
        ),
        _collinear("r0", "l2"),
        _collinear("r4", "l1"),
        _hv("r1", "vertical"),
        _hv("r2", "horizontal"),
        _coincident("r2.end", "l3"),
        _dim(["l3", "r1"], "0.5 mm"),
        _dim(["r4"], f"{Z_ARCH_BOT - Z_RAMP_TOP:.2f} mm", "length"),
        _dim(["r0", "r2"], f"{Z_ARCH_BOT - Z_ARCH_BEVEL:.2f} mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"base_spine_width / 2 + print_clearance + {X_LEFT_WALL - X_ZSTOP_CHEEK:.2f} mm",
            direction="negative",
            operation="join",
            targets=[BODY_LEFT],
            name="CollarL_ArchRamp45_Ext",
        ),
    ])
    f_collar.extend(["CollarL_ArchRamp45_Sk", "CollarL_ArchRamp45_Ext"])
    cmds.append(SC.group_timeline("360 Spine Collar Left (Associative)", features=f_collar))

    # ------------------------------------------------------------------
    # Folder 3: Stiffened 10.5 mm Rear L-Web, S-Curve Top Hood, Front Rib & Servo Flange
    # ------------------------------------------------------------------
    f_lplate: List[str] = []

    # 3a. Open Vertical 10.50 mm Rear L-Web (Y=[107.50, 118.00]):
    #     On named `Focus_LWebFront_Plane` (offset -8.35 mm off Microscope_Frame rear spine: u=-X, v=+Z, normal=+Y!)
    lweb_uv = [
        [abs(X_FLANGE_OUT), Z_TOP_BED],       # w0 -> [17.75, 183.5] (horiz on l1)
        [IN_X + 0.5, Z_TOP_BED],              # w1 -> [17.75, 155.5] (vert, 0.5 mm past l3!)
        [IN_X + 0.5, Z_BOT_COLLAR],           # w2 -> [31.0, 155.5]  (horiz on l2)
        [abs(X_LWEB_STEP), Z_BOT_COLLAR],     # w3 -> [31.0, 145.5]  (vert)
        [abs(X_LWEB_STEP), 145.50],           # w4 -> [53.0, 123.5]  (45° sweep!)
        [53.00, Z_FLANGE_BOT],                # w5 -> [66.5, 123.5]  (horiz)
        [abs(X_FLANGE_OUT), Z_FLANGE_BOT],    # w6 -> [66.5, 183.5]  (vert, 3.7 mm outside XL430 l4!)
    ]
    cmds.extend([
        SC.cmd("sketch.create", plane="Focus_LWebFront_Plane", name="Focus_OpenLWeb_10_5mm_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [-10.0, Y_REAR_OUT, Z_TOP_BED], "body": BODY_LEFT},      # l1: horizontal Z=183.50
                {"edge": [-10.0, Y_REAR_OUT, Z_BOT_COLLAR], "body": BODY_LEFT},   # l2: horizontal Z=155.50
                {"edge": [-IN_X, IN_YR - 2.25, 170.0], "body": BODY_LEFT},        # l3: vertical u=+17.25 (moves w/ spine!)
                XL430_FRONT_CASE_FACE,                                             # l4: vertical u=+62.80 (XL430 front!)
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.line", points=lweb_uv, closed=True, infer=False, ids=["w0", "w1", "w2", "w3", "w4", "w5", "w6"]),
        _collinear("w0", "l1"),
        _collinear("w2", "l2"),
        _hv("w5", "horizontal"),
        *[_hv(wid, "vertical") for wid in ("w1", "w3", "w6")],
        _dim(["w1", "l3"], "0.5 mm"),
        _dim(["w6", "l4"], f"{abs(X_FLANGE_OUT) - 62.80:.2f} mm"),
        _dim(["w5", "w0"], f"{Z_TOP_BED - Z_FLANGE_BOT:.2f} mm"),
        _dim(["w5"], "13.5 mm", "length"),
        _dim(["w4.end", "w3.end"], "22.0 mm", "horizontal"),
        _dim(["w3"], "10.0 mm", "length"),
        SC.cmd("sketch.fillet", point="w2.end", radius="2.5 mm"),
        SC.cmd("sketch.fillet", point="w3.end", radius="4.0 mm"),
        SC.cmd("sketch.fillet", point="w4.end", radius="6.0 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{Y_WEB_REAR - Y_WEB_FRONT:.4f} mm",
            direction="positive",  # +Y along Focus_LWebFront_Plane normal!
            operation="join",
            targets=[BODY_LEFT],
            name="Focus_OpenLWeb_10_5mm_Ext",
        ),
    ])
    f_lplate.extend(["Focus_OpenLWeb_10_5mm_Sk", "Focus_OpenLWeb_10_5mm_Ext"])

    # 3b. Open Vertical -X Servo Mounting Flange (X=[-66.50, -62.90], 3.60 mm thick):
    #     Directly on live -X outer face of `Focus_OpenLWeb_10_5mm_Ext` (`x_dir=-Y, y_dir=+Z, normal=-X`)!
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [X_FLANGE_OUT, 112.5, 155.0]},
            activate_part=False,
            project_edges=False,
            name="Focus_ServoFlange_Sk",
        ),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [X_FLANGE_OUT, 112.5, Z_TOP_BED], "body": BODY_LEFT},         # l1: horizontal Z=183.50
                {"edge": [X_FLANGE_OUT, 112.5, Z_FLANGE_BOT], "body": BODY_LEFT},      # l2: horizontal Z=123.50
                {"edge": [X_FLANGE_OUT, Y_WEB_REAR, 155.0], "body": BODY_LEFT},        # l3: vertical u=-118.00
                {"edge": [-X_ZSTOP_CHEEK, Y_FRONT_CHEEK, 161.0], "body": BODY_LEFT},   # l4: vertical u=-70.50
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [-Y_FLANGE_FRONT, Z_FLANGE_BOT],  # f0 -> [-118.0, 123.5] (on l2)
                [-Y_WEB_REAR, Z_FLANGE_BOT],      # f1 -> [-118.0, 183.5] (on l3)
                [-Y_WEB_REAR, Z_TOP_BED],         # f2 -> [-70.5, 183.5]  (on l1)
                [-Y_FLANGE_FRONT, Z_TOP_BED],     # f3 -> [-70.5, 123.5]  (on l4)
            ],
            closed=True,
            infer=False,
            ids=["f0", "f1", "f2", "f3"],
        ),
        _collinear("f0", "l2"),
        _collinear("f1", "l3"),
        _collinear("f2", "l1"),
        _collinear("f3", "l4"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{X_FLANGE_IN - X_FLANGE_OUT:.4f} mm",
            direction="negative",  # -(-X) = +X inward through 3.60 mm flange!
            operation="join",
            targets=[BODY_LEFT],
            name="Focus_ServoFlange_Ext",
        ),
    ])
    f_lplate.extend(["Focus_ServoFlange_Sk", "Focus_ServoFlange_Ext"])

    # 3c. Bed-Coplanar 9.00 mm Top Stiffening Hood (Z=[174.50, 183.50], flush w/ Z_TOP_BED!):
    #     0-DOF black sketch locked to projected Spine Left/Front + Servo Flange Outer/Front + Rear L-Web!
    cmds.extend([
        SC.cmd("sketch.create", plane="Focus_BedTop_Plane", name="Focus_TopStiffHood_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[
                FRAME_SPINE_LEFT_EDGE,                                           # l1: Spine Left X=-17
                FRAME_SPINE_FRONT_EDGE,                                          # l2: Spine Front Y=77.35
                {"edge": [X_FLANGE_OUT, 94.0, Z_TOP_BED], "body": BODY_LEFT},    # l3: Flange Outer X=-66.50
                {"edge": [-64.5, Y_FLANGE_FRONT, Z_TOP_BED], "body": BODY_LEFT}, # l4: Flange Front Y=70.50
                {"edge": [-45.0, Y_WEB_REAR, Z_TOP_BED], "body": BODY_LEFT},     # l5: Rear L-Web Y=118.00
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [X_FLANGE_OUT, Y_FLANGE_FRONT],        # h0 -> [-29.0, 70.5] (on l4)
                [X_LEFT_COLLAR - 6.0, Y_FLANGE_FRONT], # h1 -> [-26.0, 67.8] (42° tangent S-curve!)
                [X_LEFT_COLLAR - 3.0, Y_FRONT_ARCH],   # h2 -> [-21.0, 67.8] (flush planar Y=67.80!)
                [X_LEFT_COLLAR + 2.0, Y_FRONT_ARCH],   # h3 -> [-21.0, 118.0] (vert inside collar wall)
                [X_LEFT_COLLAR + 2.0, Y_WEB_REAR],     # h4 -> [-66.5, 118.0] (on l5)
                [X_FLANGE_OUT, Y_WEB_REAR],            # h5 -> [-66.5, 70.5] (on l3)
            ],
            closed=True,
            infer=False,
            ids=["h0", "h1", "h2", "h3", "h4", "h5"],
        ),
        _collinear("h0", "l4"),
        _collinear("h4", "l5"),
        _collinear("h5", "l3"),
        _hv("h2", "horizontal"),
        _hv("h3", "vertical"),
        _dim(["h3", "l1"], f"print_clearance + {X_LEFT_WALL - 2.0:.2f} mm"),
        _dim(["h2", "l2"], "print_clearance + 9.3 mm"),
        _dim(["h2.start", "h3"], "5.0 mm", "horizontal"),
        _dim(["h0.end", "h2.start"], "3.0 mm", "horizontal"),
        SC.cmd("sketch.fillet", points=["h0.end", "h1.end"], radius="3.0 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{Z_TOP_BED - Z_HOOD_BOT:.4f} mm",
            direction="negative",
            operation="join",
            targets=[BODY_LEFT],
            name="Focus_TopStiffHood_Ext",
        ),
    ])
    f_lplate.extend(["Focus_TopStiffHood_Sk", "Focus_TopStiffHood_Ext"])

    # 3d. Vertical Tapered Front Edge-Rib (Y=[70.50, 74.30], R3.5 top blend & R4.0 knee):
    #     Directly on live -Y front face of `Focus_ServoFlange_Ext` / `Focus_TopStiffHood_Ext` (`x_dir=+X, y_dir=+Z, normal=-Y`)!
    front_rib_xz = [
        [X_FLANGE_OUT, Z_TOP_BED],       # fr0 -> [-36.0, 183.5] (on l2)
        [-36.00, Z_TOP_BED],             # fr1 -> [-36.0, 174.5] (vert)
        [-36.00, Z_HOOD_BOT],            # fr2 -> [-44.0, 174.5] (on l4)
        [X_FRONT_RIB_TOP, Z_HOOD_BOT],   # fr3 -> [-54.0, 123.5] (taper)
        [X_FRONT_RIB_BOT, Z_FLANGE_BOT], # fr4 -> [-66.5, 123.5] (on l3)
        [X_FLANGE_OUT, Z_FLANGE_BOT],    # fr5 -> [-66.5, 183.5] (on l1)
    ]
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [-64.5, Y_FLANGE_FRONT, 155.0]},
            activate_part=False,
            project_edges=False,
            name="Focus_FrontEdgeRib_Sk",
        ),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [X_FLANGE_OUT, Y_FLANGE_FRONT, 150.0], "body": BODY_LEFT}, # l1: vertical X=-66.50
                {"edge": [-50.0, Y_FLANGE_FRONT, Z_TOP_BED], "body": BODY_LEFT},    # l2: horizontal Z=183.50
                {"edge": [-64.5, Y_FLANGE_FRONT, Z_FLANGE_BOT], "body": BODY_LEFT}, # l3: horizontal Z=123.50
                {"edge": [-45.0, Y_FLANGE_FRONT, Z_HOOD_BOT], "body": BODY_LEFT},   # l4: horizontal Z=174.50
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.line", points=front_rib_xz, closed=True, infer=False, ids=["fr0", "fr1", "fr2", "fr3", "fr4", "fr5"]),
        _collinear("fr5", "l1"),
        _collinear("fr0", "l2"),
        _collinear("fr4", "l3"),
        _collinear("fr2", "l4"),
        _hv("fr1", "vertical"),
        _dim(["fr0"], "30.5 mm", "length"),
        _dim(["fr2"], "8.0 mm", "length"),
        _dim(["fr4"], "12.5 mm", "length"),
        SC.cmd("sketch.fillet", point="fr2.end", radius="3.5 mm"),
        SC.cmd("sketch.fillet", point="fr3.end", radius="4.0 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{Y_FRONT_RIB_IN - Y_FLANGE_FRONT:.4f} mm",
            direction="negative",
            operation="join",
            targets=[BODY_LEFT],
            name="Focus_FrontEdgeRib_Ext",
        ),
    ])
    f_lplate.extend(["Focus_FrontEdgeRib_Sk", "Focus_FrontEdgeRib_Ext"])
    cmds.append(SC.group_timeline("Stiffened Open L-Web, Top Hood & Front Rib", features=f_lplate))

    # ------------------------------------------------------------------
    # Folder 4: Interior Rolling Fillets FIRST + Matched Outer Vertical Corners
    # ------------------------------------------------------------------
    f_fillet: List[str] = []
    cmds.extend([
        _fillet(
            [[X_FLANGE_IN, Y_WEB_FRONT, 150.0], [X_LEFT_COLLAR, Y_WEB_FRONT, 164.0]],
            2.2, body=BODY_LEFT, tangent_chain=False, corner="rolling", name="IntFillet_LWebFront_R2_2",
        ),
        _fillet(
            [[X_LEFT_COLLAR, Y_WEB_REAR, 170.0]],
            3.0, body=BODY_LEFT, tangent_chain=False, corner="rolling", name="IntFillet_CollarRear_R3_0",
        ),
        _fillet(
            [[X_FLANGE_IN, Y_FRONT_RIB_IN, 150.0]],
            1.6, body=BODY_LEFT, tangent_chain=False, corner="rolling", name="IntFillet_FrontRib_R1_6",
        ),
        _fillet(
            [
                [round(X_FLANGE_IN + 1.6 * (1.0 - math.sqrt(0.5)), 3), round(Y_FRONT_RIB_IN + 1.6 * (1.0 - math.sqrt(0.5)), 3), Z_HOOD_BOT],
                [X_FLANGE_IN, 91.0, Z_HOOD_BOT],
                [round(X_FLANGE_IN + 2.2 * (1.0 - math.sqrt(0.5)), 3), round(Y_WEB_FRONT - 2.2 * (1.0 - math.sqrt(0.5)), 3), Z_HOOD_BOT],
                [-42.0, Y_WEB_FRONT, Z_HOOD_BOT],
                [round(X_LEFT_COLLAR - 2.2 * (1.0 - math.sqrt(0.5)), 3), round(Y_WEB_FRONT - 2.2 * (1.0 - math.sqrt(0.5)), 3), Z_HOOD_BOT],
                [X_LEFT_COLLAR, 88.0, Z_HOOD_BOT],
            ],
            1.4, body=BODY_LEFT, tangent_chain=False, corner="rolling", name="IntFillet_TopHoodCeil_R1_4",
        ),
        _fillet(
            [[-X_ZSTOP_CHEEK, 73.8, Z_ARCH_BOT]],
            1.4, body=BODY_LEFT, tangent_chain=False, corner="rolling", name="IntFilletL_ZStopStep_R1_4",
        ),
        _fillet(
            [[X_LEFT_COLLAR, Y_REAR_OUT, 170.0]],
            2.0, body=BODY_LEFT, tangent_chain=False, corner="rolling", name="ExtCorner_CollarRear_R2_0",
        ),
        _fillet(
            [[X_FLANGE_OUT, Y_WEB_REAR, 150.0], [X_FLANGE_OUT, Y_FLANGE_FRONT, 150.0]],
            2.5, body=BODY_LEFT, tangent_chain=False, corner="rolling", name="ExtCorner_FlangeOuter_R2_5",
        ),
    ])
    f_fillet.extend([
        "IntFillet_LWebFront_R2_2", "IntFillet_CollarRear_R3_0", "IntFillet_FrontRib_R1_6",
        "IntFillet_TopHoodCeil_R1_4", "IntFilletL_ZStopStep_R1_4",
        "ExtCorner_CollarRear_R2_0", "ExtCorner_FlangeOuter_R2_5",
    ])
    cmds.append(SC.group_timeline("Interior Rolling Fillets & Matched Corners", features=f_fillet))

    # ------------------------------------------------------------------
    # Folder 5: Onshape `Lighten` Unified CNC Pocket & Projected-Edge Fasteners
    # ------------------------------------------------------------------
    f_detail: List[str] = []

    # 5a. Unified Onshape `Lighten` Dual-Bay CNC Pocket DIRECTLY on live rear `+Y = 118.00` face!
    #     Verified local axes on live `+Y = 118.00` face: origin=[0, 118, 0], x_dir=[-1, 0, 0] (u=-X), y_dir=[0, 0, 1] (v=+Z).
    #     Visible engineering dims measured straight from projected outer L-web silhouette (`4.8 mm` walls + `4.2 mm` diagonal Warren rib!).
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [-48.0, Y_WEB_REAR, 160.0]},
            activate_part=False,
            project_edges=False,
            name="LightenPocket_All_Sk",
        ),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [-48.0, Y_WEB_REAR, Z_TOP_BED], "body": BODY_LEFT},      # l1: Top Bed (v=183.50, horiz)
                {"edge": [X_FLANGE_OUT, 115.5, 150.0], "body": BODY_LEFT},        # l2: Outer Flange -X vertical edge (u=66.50, vert!)
                {"edge": [X_LWEB_STEP, Y_WEB_REAR, 150.0], "body": BODY_LEFT},    # l3: Right Step (u=31.00, vert)
                {"edge": [-59.7, Y_WEB_REAR, Z_FLANGE_BOT], "body": BODY_LEFT},   # l4: Bottom Edge (v=123.50, horiz)
            ],
            construction=True,
            projection_link=True,
        ),
        # Upper-Left Lighten Bay (u = -X, v = +Z)
        SC.cmd(
            "sketch.line",
            points=[
                [61.70, 178.70],  # u0 -> [38.70, 178.70] (horiz, 4.8 mm below l1)
                [38.70, 178.70],  # u1 -> [61.70, 154.46] (46.5° diagonal Warren rib edge!)
                [61.70, 154.46],  # u2 -> [61.70, 178.70] (vert, 4.8 mm inside l2)
            ],
            closed=True,
            infer=False,
            ids=["u0", "u1", "u2"],
        ),
        _hv("u0", "horizontal"),
        _hv("u2", "vertical"),
        _dim(["u0", "l1"], "4.8 mm"),
        _dim(["u2", "l2"], "4.8 mm"),
        _dim(["u0"], "23.0 mm", "length"),
        _dim(["u2"], "24.24 mm", "length"),
        # Lower-Right Lighten Bay (u = -X, v = +Z) — diagonal rib `b0` parallel & 4.20 mm from `u1`!
        SC.cmd(
            "sketch.line",
            points=[
                [61.70, 148.36],  # b0 -> [35.80, 175.65] (parallel & 4.2 mm from u1!)
                [35.80, 175.65],  # b1 -> [35.80, 147.80] (vert, 4.8 mm inside l3!)
                [35.80, 147.80],  # b2 -> [53.80, 128.80] (parallel to u1, 46.5°!)
                [53.80, 128.80],  # b3 -> [61.70, 137.13] (46.5° chevron)
                [61.70, 137.13],  # b4 -> [61.70, 148.36] (collinear w/ u2, 4.8 mm inside l2!)
            ],
            closed=True,
            infer=False,
            ids=["b0", "b1", "b2", "b3", "b4"],
        ),
        _parallel("b0", "u1"),
        _dim(["b0", "u1"], "4.2 mm"),
        _hv("b1", "vertical"),
        _dim(["b1", "l3"], "4.8 mm"),
        _collinear("b4", "u2"),
        _parallel("b2", "u1"),
        _dim(["b3.start", "l4"], "5.3 mm", "vertical"),
        _dim(["b3.start", "l2"], "12.7 mm", "horizontal"),
        _dim(["b4.start", "l4"], "13.63 mm", "vertical"),
        SC.cmd("sketch.fillet", points=["u0.end", "u1.end", "u2.end", "b0.end", "b1.end", "b2.end", "b3.end", "b4.end"], radius="2.6 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="3.0 mm",
            direction="negative",  # -(+Y) = -Y into the 10.5 mm L-Web (leaves 7.5 mm solid floor!)
            operation="cut",
            targets=[BODY_LEFT],
            name="LightenPocket_All_Cut",
        ),
        # Continuous R1.5 floor fillets + 0.5 mm rim chamfers on BOTH CNC bays
        _fillet(
            [[-50.2, Y_WEB_REAR - 3.0, 178.70], [-35.80, Y_WEB_REAR - 3.0, 161.7]],
            1.5, body=BODY_LEFT, tangent_chain=True, corner="rolling", name="LightenPocket_All_FloorFillet",
        ),
        SC.chamfer_edges(
            [[-50.2, Y_WEB_REAR, 178.70], [-35.80, Y_WEB_REAR, 161.7]],
            0.5, body=BODY_LEFT, tangent_chain=True, name="LightenPocket_All_RimChamfer",
        ),
    ])
    f_detail.extend([
        "LightenPocket_All_Sk", "LightenPocket_All_Cut",
        "LightenPocket_All_FloorFillet", "LightenPocket_All_RimChamfer",
    ])

    # 5b. 3x Direct-Tap M3 Pilot Bores (`m3_tap_dia = Ø2.8 mm`) in ONE unified projected-edge sketch on `Left_Seam_Plane`!
    cmds.extend([
        SC.cmd("sketch.create", plane="Left_Seam_Plane", activate_part=False, project_edges=False, name="TapM3_All_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [-SEAM_HALF, Y_FRONT_ARCH, 178.0], "body": BODY_LEFT},  # l1: Front Arch (Y=67.80)
                {"edge": [-SEAM_HALF, 72.45, Z_TOP_BED], "body": BODY_LEFT},     # l2: Top Bed (Z=183.50)
                {"edge": [-SEAM_HALF, Y_REAR_OUT, 170.0], "body": BODY_LEFT},    # l3: Rear Outer (Y=125.30)
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[73.30, 178.00], diameter=2.8, connect=False),   # c1: front
        SC.cmd("sketch.circle.center", center=[119.85, 176.50], diameter=2.8, connect=False),  # c2: rear high
        SC.cmd("sketch.circle.center", center=[119.85, 162.00], diameter=2.8, connect=False),  # c3: rear low
        _dim(["c1"], "m3_tap_dia", "diameter"),
        _equal(["c1", "c2", "c3"]),
        _dim(["c1.center", "l1"], "5.5 mm"),
        _dim(["c1.center", "l2"], "5.5 mm"),
        _dim(["c2.center", "l3"], "5.45 mm"),
        _dim(["c2.center", "l2"], "7.0 mm"),
        _hv_pts("c2.center", "c3.center", "vertical"),
        _dim(["c2.center", "c3.center"], "14.5 mm", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{M3_TAP_DEPTH + 0.2:.4f} mm",
            direction="negative",
            operation="cut",
            targets=[BODY_LEFT],
            name="TapM3_All_Ext",
        ),
    ])
    f_detail.extend(["TapM3_All_Sk", "TapM3_All_Ext"])

    # 5c. Central Ø20.80 mm XL430 Horn Bore DIRECTLY on live `-X = -66.50` Flange face (concentric w/ live XL430 horn!)
    #     Verified local axes on live `-X` face: origin=[-66.5, 0, 0], x_dir=[0, -1, 0] (u=-Y), y_dir=[0, 0, 1] (v=+Z).
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [X_FLANGE_OUT, 90.5, 155.0]},
            activate_part=False,
            project_edges=False,
            name="Servo_HornBore_Sk",
        ),
        SC.cmd("sketch.project", refs=[XL430_HORN_FACE], construction=True, projection_link=True),  # a1/a2 centered at p1=[-90.5, 135.5]
        SC.cmd("sketch.circle.center", center=[-SF_Y, SF_Z], diameter=20.8, connect=False),
        _concentric("c1", "a1"),
        _dim(["c1"], "20.8 mm", "diameter"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{(X_FLANGE_IN - X_FLANGE_OUT) + 0.5:.4f} mm",
            direction="negative",  # -(-X) = +X through 3.6 mm Servo Flange!
            operation="cut",
            targets=[BODY_LEFT],
            name="Servo_HornBore_Ext",
        ),
    ])
    f_detail.extend(["Servo_HornBore_Sk", "Servo_HornBore_Ext"])

    # 5d. 4x Flush DIN 7991 Countersunk M2.5 Bores (`Ø3.10 mm` thru + `0.95 mm` 45° CSK) in ONE unified sketch
    #     directly on live `-X` Servo Flange face, dimensioned symmetrically around projected XL430 horn center `p1`!
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [X_FLANGE_OUT, 90.5, 155.0]},
            activate_part=False,
            project_edges=False,
            name="ServoM25_All_Sk",
        ),
        SC.cmd("sketch.project", refs=[XL430_HORN_FACE], construction=True, projection_link=True),  # p1 = [-90.5, 135.5]
        SC.cmd("sketch.circle.center", center=[-(SF_Y - 11.0), SF_Z - 8.0], diameter=3.1, connect=False),   # c1: low front (-79.5, 127.5)
        SC.cmd("sketch.circle.center", center=[-(SF_Y + 11.0), SF_Z - 8.0], diameter=3.1, connect=False),   # c2: low rear (-101.5, 127.5)
        SC.cmd("sketch.circle.center", center=[-(SF_Y - 11.0), SF_Z + 32.0], diameter=3.1, connect=False),  # c3: high front (-79.5, 167.5)
        SC.cmd("sketch.circle.center", center=[-(SF_Y + 11.0), SF_Z + 32.0], diameter=3.1, connect=False),  # c4: high rear (-101.5, 167.5)
        _dim(["c1"], "3.1 mm", "diameter"),
        _equal(["c1", "c2", "c3", "c4"]),
        _hv_pts("c1.center", "c2.center", "horizontal"),
        _hv_pts("c3.center", "c4.center", "horizontal"),
        _hv_pts("c1.center", "c3.center", "vertical"),
        _hv_pts("c2.center", "c4.center", "vertical"),
        _dim(["p1", "c1.center"], "11.0 mm", "horizontal"),
        _dim(["c1.center", "c2.center"], "22.0 mm", "horizontal"),
        _dim(["p1", "c1.center"], "8.0 mm", "vertical"),
        _dim(["c1.center", "c3.center"], "40.0 mm", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{(X_FLANGE_IN - X_FLANGE_OUT) + 0.5:.4f} mm",
            direction="negative",
            operation="cut",
            targets=[BODY_LEFT],
            name="ServoM25_All_Ext",
        ),
        SC.chamfer_edges(
            [[X_FLANGE_OUT, round(b["y"] + 1.55, 4), round(b["z"], 4)] for b in SERVO_BOLTS],
            0.95, body=BODY_LEFT, tangent_chain=False, name="ServoM25_FlushCSK_0_95mm",
        ),
    ])
    f_detail.extend(["ServoM25_All_Sk", "ServoM25_All_Ext", "ServoM25_FlushCSK_0_95mm"])
    cmds.append(SC.group_timeline("Onshape Lighten CNC Pocket & Fasteners", features=f_detail))

    # ------------------------------------------------------------------
    # Folder 6: Continuous Exterior Edge Chamfers (`tangent_chain=True`, `0.5 mm`, sharp Z=183.5 bed!)
    #           + FrontRib Roof Root Fillet (`R1.4 mm`)
    # ------------------------------------------------------------------
    f_ext_l: List[str] = []
    if seeds:
        cmds.append(SC.chamfer_edges(
            seeds, 0.5, body=BODY_LEFT, tangent_chain=True, name="ExtContinuousL_Chamfer_0_5mm"
        ))
        f_ext_l.append("ExtContinuousL_Chamfer_0_5mm")
    cmds.append(_fillet(
        [[-55.0, Y_FRONT_RIB_IN, Z_HOOD_BOT]],
        1.4, body=BODY_LEFT, tangent_chain=False, corner="rolling", name="IntFillet_FrontRibRoof_R1_4",
    ))
    f_ext_l.append("IntFillet_FrontRibRoof_R1_4")
    cmds.append(SC.group_timeline("Continuous Exterior Chamfers Left (0.5 mm)", features=f_ext_l))

    cmds.append(SC.assign_appearance(bodies=[BODY_LEFT], color=COLOR_PLATE))
    return cmds


# ==============================================================================
# PART 2: `P2_Focus_Collar_Right` (5 Clean 0-DOF Projected-Edge Sketches)
# ==============================================================================

def _build_right_component_commands(
    *,
    chamfer_seeds: Optional[Sequence[Sequence[float]]] = None,
) -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = [
        SC.cmd("component.create", name=BODY_RIGHT, parent=0, grounded=False, activate=True),
    ]

    # ------------------------------------------------------------------
    # Folder 1: Associative Reference Planes
    # ------------------------------------------------------------------
    f_planes = ["CollarR_BedTop_Plane", "Right_Seam_Plane"]
    cmds.append(SC.cmd(
        "construct.plane.offset",
        base=FRAME_SHOULDER_FACE,
        offset="28.5 mm",
        name="CollarR_BedTop_Plane",
    ))
    cmds.append(SC.cmd(
        "construct.plane.offset",
        base="YZ",
        offset="clamp_seam_gap / 2 - 0.5 mm",
        name="Right_Seam_Plane",
    ))
    cmds.append(SC.group_timeline("Focus Right Reference Planes", features=f_planes))

    # ------------------------------------------------------------------
    # Folder 2: 360° Upper-Spine Collar Right Half (Live `sketch.project` -> `0` origin dims!)
    # ------------------------------------------------------------------
    f_collar: List[str] = []

    cmds.extend([
        SC.cmd("sketch.create", plane="CollarR_BedTop_Plane", name="CollarR_MainC_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[FRAME_SPINE_RIGHT_EDGE, FRAME_SPINE_FRONT_EDGE, FRAME_SPINE_REAR_FACE],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [X_ZSTOP_CHEEK, Y_FRONT_CHEEK],   # e0 -> [25.0, 70.5] (horiz)
                [X_RIGHT_COLLAR, Y_FRONT_CHEEK],  # e1 -> [25.0, 125.3] (vert)
                [X_RIGHT_COLLAR, Y_REAR_OUT],     # e2 -> [1.1, 125.3] (horiz)
                [SEAM_HALF, Y_REAR_OUT],          # e3 -> [1.1, 116.1] (vert)
                [SEAM_HALF, IN_YR],               # e4 -> [17.25, 116.1] (horiz)
                [IN_X, IN_YR],                    # e5 -> [17.25, 77.1] (vert)
                [IN_X, IN_YF],                    # e6 -> [5.5, 77.1] (horiz)
                [X_ZSTOP_CHEEK, IN_YF],           # e7 -> [5.5, 70.5] (vert)
            ],
            closed=True,
            infer=False,
            ids=["e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7"],
        ),
        *[_hv(eid, "horizontal") for eid in ("e0", "e2", "e4", "e6")],
        *[_hv(eid, "vertical") for eid in ("e1", "e3", "e5", "e7")],
        _dim(["l1", "e5"], "print_clearance"),
        _dim(["e5", "e1"], f"{X_RIGHT_WALL:.2f} mm"),
        _dim(["e6", "l2"], "print_clearance"),
        _dim(["e0", "e6"], "6.6 mm"),
        _dim(["l3", "e4"], "print_clearance"),
        _dim(["e4", "e2"], "9.2 mm"),
        _dim(["mid:l2", "e3.start"], "clamp_seam_gap / 2", "horizontal"),
        _dim(["mid:l2", "e7.start"], f"{X_ZSTOP_CHEEK:.2f} mm", "horizontal"),
        SC.cmd("sketch.fillet", points=["e4.end", "e5.end"], radius="2.25 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{Z_TOP_BED - Z_BOT_COLLAR:.4f} mm",
            direction="negative",
            operation="new",
            body_name=BODY_RIGHT,
            name="CollarR_MainC_Ext",
        ),
    ])
    f_collar.extend(["CollarR_MainC_Sk", "CollarR_MainC_Ext"])

    # 2b. Front Arch Upper Clamping Arm (Z=[172.50, 183.50], Y=[67.80, 77.10])
    cmds.extend([
        SC.cmd("sketch.create", plane="CollarR_BedTop_Plane", name="CollarR_FrontArch_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[FRAME_SPINE_RIGHT_EDGE, FRAME_SPINE_FRONT_EDGE],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [SEAM_HALF, Y_FRONT_ARCH],        # a0 -> [25.0, 67.8] (horiz)
                [X_RIGHT_COLLAR, Y_FRONT_ARCH],   # a1 -> [25.0, 80.1] (vert)
                [X_RIGHT_COLLAR, IN_YF + 3.0],    # a2 -> [17.25, 80.1] (horiz)
                [IN_X, IN_YF + 3.0],              # a3 -> [17.25, 77.1] (vert)
                [IN_X, IN_YF],                    # a4 -> [1.1, 77.1] (horiz)
                [SEAM_HALF, IN_YF],               # a5 -> [1.1, 67.8] (vert)
            ],
            closed=True,
            infer=False,
            ids=["a0", "a1", "a2", "a3", "a4", "a5"],
        ),
        *[_hv(aid, "horizontal") for aid in ("a0", "a2", "a4")],
        *[_hv(aid, "vertical") for aid in ("a1", "a3", "a5")],
        _dim(["l1", "a3"], "print_clearance"),
        _dim(["a3", "a1"], f"{X_RIGHT_WALL:.2f} mm"),
        _dim(["a4", "l2"], "print_clearance"),
        _dim(["a0", "a4"], "9.3 mm"),
        _dim(["a4", "a2"], "3.0 mm"),
        _dim(["mid:l2", "a0.start"], "clamp_seam_gap / 2", "horizontal"),
        SC.cmd("sketch.fillet", point="a3.end", radius="2.25 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{Z_TOP_BED - Z_ARCH_BOT:.4f} mm",
            direction="negative",
            operation="join",
            targets=[BODY_RIGHT],
            name="CollarR_FrontArch_Ext",
        ),
    ])
    f_collar.extend(["CollarR_FrontArch_Sk", "CollarR_FrontArch_Ext"])

    # 2c. Vertical Apron (Z=[170.00, 172.50]) + 44.0° Transition Ramp (Z=[167.20, 170.00]):
    #     Directly on live -X inner Z-stop face of `CollarR_MainC_Ext` (`x_dir=-Y, y_dir=+Z, normal=-X`)!
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [X_ZSTOP_CHEEK, 73.8, 164.0]},
            activate_part=False,
            project_edges=False,
            name="CollarR_ArchRamp45_Sk",
        ),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [SEAM_HALF, Y_FRONT_ARCH, 178.0], "body": BODY_RIGHT},       # l1: vertical u=-67.80
                {"edge": [SEAM_HALF, 72.45, Z_ARCH_BOT], "body": BODY_RIGHT},         # l2: horizontal v=172.50
                {"edge": [X_ZSTOP_CHEEK, Y_FRONT_CHEEK, 164.0], "body": BODY_RIGHT},  # l3: vertical u=-70.50
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [-Y_FRONT_ARCH, Z_ARCH_BOT],
                [-(Y_FRONT_CHEEK + 0.5), Z_ARCH_BOT],
                [-(Y_FRONT_CHEEK + 0.5), Z_ARCH_BEVEL],
                [-Y_FRONT_CHEEK, Z_ARCH_BEVEL],
                [-Y_FRONT_ARCH, Z_RAMP_TOP],
            ],
            closed=True,
            infer=False,
            ids=["r0", "r1", "r2", "r3", "r4"],
        ),
        _collinear("r0", "l2"),
        _collinear("r4", "l1"),
        _hv("r1", "vertical"),
        _hv("r2", "horizontal"),
        _coincident("r2.end", "l3"),
        _dim(["l3", "r1"], "0.5 mm"),
        _dim(["r4"], f"{Z_ARCH_BOT - Z_RAMP_TOP:.2f} mm", "length"),
        _dim(["r0", "r2"], f"{Z_ARCH_BOT - Z_ARCH_BEVEL:.2f} mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"base_spine_width / 2 + print_clearance + {X_RIGHT_WALL - X_ZSTOP_CHEEK:.2f} mm",
            direction="negative",  # -(-X) = +X outward to Right Collar outer flank!
            operation="join",
            targets=[BODY_RIGHT],
            name="CollarR_ArchRamp45_Ext",
        ),
    ])
    f_collar.extend(["CollarR_ArchRamp45_Sk", "CollarR_ArchRamp45_Ext"])
    cmds.append(SC.group_timeline("360 Spine Collar Right (Associative)", features=f_collar))

    # ------------------------------------------------------------------
    # Folder 3: Interior Rolling Fillet + Matched R2.0 Outer Vertical Corner
    # ------------------------------------------------------------------
    f_fillet = ["IntFilletR_ZStopStep_R1_4", "ExtCorner_CollarR_R2_0"]
    cmds.extend([
        _fillet(
            [[X_ZSTOP_CHEEK, 73.8, Z_ARCH_BOT]],
            1.4, body=BODY_RIGHT, tangent_chain=False, corner="rolling", name="IntFilletR_ZStopStep_R1_4",
        ),
        _fillet(
            [[X_RIGHT_COLLAR, Y_REAR_OUT, 170.0]],
            2.0, body=BODY_RIGHT, tangent_chain=False, corner="rolling", name="ExtCorner_CollarR_R2_0",
        ),
    ])
    cmds.append(SC.group_timeline("Interior Fillet & Matched Corners", features=f_fillet))

    # ------------------------------------------------------------------
    # Folder 4: Clean Solid Flank + Unified M3 Clearance & Concentric Outer-Face Counterbores
    # ------------------------------------------------------------------
    f_detail: List[str] = []

    # 4a. Unified 3x M3 Clearance Bores (`m3_hole_dia = Ø3.4 mm`) anchored to projected Collar edges!
    cmds.extend([
        SC.cmd("sketch.create", plane="Right_Seam_Plane", activate_part=False, project_edges=False, name="ClearM3_All_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [SEAM_HALF, Y_FRONT_ARCH, 178.0], "body": BODY_RIGHT},  # l1: Front Arch (Y=67.80)
                {"edge": [SEAM_HALF, 72.45, Z_TOP_BED], "body": BODY_RIGHT},     # l2: Top Bed (Z=183.50)
                {"edge": [SEAM_HALF, Y_REAR_OUT, 170.0], "body": BODY_RIGHT},    # l3: Rear Outer (Y=125.30)
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[73.30, 178.00], diameter=3.4, connect=False),   # c1: front
        SC.cmd("sketch.circle.center", center=[119.85, 176.50], diameter=3.4, connect=False),  # c2: rear high
        SC.cmd("sketch.circle.center", center=[119.85, 162.00], diameter=3.4, connect=False),  # c3: rear low
        _dim(["c1"], "m3_hole_dia", "diameter"),
        _equal(["c1", "c2", "c3"]),
        _dim(["c1.center", "l1"], "5.5 mm"),
        _dim(["c1.center", "l2"], "5.5 mm"),
        _dim(["c2.center", "l3"], "5.45 mm"),
        _dim(["c2.center", "l2"], "7.0 mm"),
        _hv_pts("c2.center", "c3.center", "vertical"),
        _dim(["c2.center", "c3.center"], "14.5 mm", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="base_spine_width / 2 + 14 mm",
            direction="positive",
            operation="cut",
            targets=[BODY_RIGHT],
            name="ClearM3_All_Ext",
        ),
    ])
    f_detail.extend(["ClearM3_All_Sk", "ClearM3_All_Ext"])

    # 4b. 3x Ø6.20 x 3.50 mm Counterbores DIRECTLY on live outer `+X` face, CONCENTRIC with projected `ClearM3` bores!
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [X_RIGHT_COLLAR, 96.0, 170.0]},
            activate_part=False,
            project_edges=False,
            name="CBoreM3_All_Sk",
        ),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [X_RIGHT_COLLAR, 73.30 + 1.70, 178.00], "body": BODY_RIGHT},   # c_p1 (circle/arc)
                {"edge": [X_RIGHT_COLLAR, 119.85 + 1.70, 176.50], "body": BODY_RIGHT},  # c_p2
                {"edge": [X_RIGHT_COLLAR, 119.85 + 1.70, 162.00], "body": BODY_RIGHT},  # c_p3
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[73.30, 178.00], diameter=M3_CB_DIA, connect=False),
        SC.cmd("sketch.circle.center", center=[119.85, 176.50], diameter=M3_CB_DIA, connect=False),
        SC.cmd("sketch.circle.center", center=[119.85, 162.00], diameter=M3_CB_DIA, connect=False),
        # Note: projecting 3 full circular edges creates curves c1, c2, c3 -> drawn circles are c4, c5, c6!
        _concentric("c4", "c1"),
        _concentric("c5", "c2"),
        _concentric("c6", "c3"),
        _dim(["c4"], f"{M3_CB_DIA:.2f} mm", "diameter"),
        _equal(["c4", "c5", "c6"]),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{M3_CB_DEPTH:.4f} mm",
            direction="negative",
            operation="cut",
            targets=[BODY_RIGHT],
            name="CBoreM3_All_Ext",
        ),
    ])
    f_detail.extend(["CBoreM3_All_Sk", "CBoreM3_All_Ext"])
    cmds.append(SC.group_timeline("M3 Clearance & Concentric Outer Counterbores", features=f_detail))

    # ------------------------------------------------------------------
    # Folder 5: Continuous Exterior Edge Chamfers (`tangent_chain=True`, `0.5 mm`, incl. Z=183.5 top!)
    # ------------------------------------------------------------------
    if chamfer_seeds is None:
        cmds.append(SC.chamfer_edges(
            RIGHT_EXT_CHAMFER_HORIZ_SEEDS, 0.5, body=BODY_RIGHT, tangent_chain=True, name="ExtContinuousR_Horiz_0_5mm"
        ))
        cmds.append(SC.chamfer_edges(
            RIGHT_EXT_CHAMFER_VERT_SEEDS, 0.5, body=BODY_RIGHT, tangent_chain=True, name="ExtContinuousR_Vert_0_5mm"
        ))
        cmds.append(SC.group_timeline(
            "Continuous Exterior Chamfers Right (0.5 mm)",
            features=["ExtContinuousR_Horiz_0_5mm", "ExtContinuousR_Vert_0_5mm"],
        ))
    elif list(chamfer_seeds):
        cmds.append(SC.chamfer_edges(
            list(chamfer_seeds), 0.5, body=BODY_RIGHT, tangent_chain=True, name="ExtContinuousR_Chamfer_0_5mm"
        ))
        cmds.append(SC.group_timeline("Continuous Exterior Chamfers Right (0.5 mm)", features=["ExtContinuousR_Chamfer_0_5mm"]))

    cmds.append(SC.assign_appearance(bodies=[BODY_RIGHT], color=COLOR_CLAMP))
    return cmds


# ==============================================================================
# Public Master-Stitcher Entry Point (`scripts/sc_build_master.py`)
# ==============================================================================

def build_focus_mod_commands(
    *,
    left_chamfer_seeds: Optional[Sequence[Sequence[float]]] = None,
    right_chamfer_seeds: Optional[Sequence[Sequence[float]]] = None,
) -> List[SC.Cmd]:
    """Return full associative Focus mod command list for stitching into `cad/microscope_motorized_master.sc`.

    Creates `P2_Focus_OpenLPlate_Left` and `P2_Focus_Collar_Right` under root (`parent=0`) and
    ends cleanly with `component.activate(0)`. Does NOT re-add shared top-level parameters.
    """
    cmds: List[SC.Cmd] = []
    cmds.extend(_build_left_component_commands(chamfer_seeds=left_chamfer_seeds))
    cmds.extend(_build_right_component_commands(chamfer_seeds=right_chamfer_seeds))
    cmds.append(SC.activate_component(0))
    return cmds


# ==============================================================================
# Strict Sketch Hygiene Audit + Full Verification Suite
# ==============================================================================

def audit_focus_sketches(sc_path: Path, eval_data: Dict[str, Any]) -> Dict[str, Any]:
    """Audit EVERY sketch in `P2_Focus_OpenLPlate_Left` and `P2_Focus_Collar_Right` for Pass 4 Sketch Hygiene."""
    with zipfile.ZipFile(sc_path) as zf:
        doc = json.loads(zf.read("document.json"))
    comps = {c["id"]: c["name"] for c in doc.get("components", [])}
    dof_by_name = {s["name"]: s.get("dof") for s in eval_data.get("sketches", [])}

    rows: List[Dict[str, Any]] = []
    total_nonproj_fixed = 0
    total_nonzero_dof = 0
    total_origin_dims = 0
    total_no_links = 0
    total_custom_planes = 0

    for f in doc.get("features", []):
        cname = comps.get(f.get("component"), "")
        if cname not in (BODY_LEFT, BODY_RIGHT) or f.get("type") != "sketch":
            continue
        sk = f["sketch"]
        pl = f.get("plane") or sk.get("plane") or {}
        pl_type = pl.get("type") if isinstance(pl, dict) else str(pl)
        if pl_type == "custom":
            total_custom_planes += 1
        pts = sk.get("points", [])
        cons = sk.get("constraints", [])
        links = sk.get("links", [])
        nonproj_fixed = [p for p in pts if p.get("fixed") and not p.get("link") and p.get("id") != "origin"]
        dims = [c for c in cons if ("value" in c or "param" in c) and not c.get("driven")]
        origin_dims = [c for c in dims if c.get("p") == 0 or c.get("q") == 0]
        dof = dof_by_name.get(f["name"])

        total_nonproj_fixed += len(nonproj_fixed)
        if dof != 0:
            total_nonzero_dof += 1
        total_origin_dims += len(origin_dims)
        if len(links) == 0:
            total_no_links += 1

        row = {
            "component": cname,
            "sketch": f["name"],
            "plane_type": pl_type,
            "dof": dof,
            "nonproj_fixed_pts": len(nonproj_fixed),
            "projected_links": len(links),
            "visible_dims": len(dims),
            "origin_dims": len(origin_dims),
            "total_constraints": len(cons),
        }
        rows.append(row)
        print(
            f"  {cname:24s} | {f['name']:28s} | plane={pl_type:12s} | dof={str(dof):2s} | fix_np={len(nonproj_fixed)} | "
            f"links={len(links)} | dims={len(dims):2d} | orig_dims={len(origin_dims)}",
            flush=True,
        )

    passed = (
        total_nonproj_fixed == 0
        and total_nonzero_dof == 0
        and total_origin_dims == 0
        and total_no_links == 0
        and total_custom_planes == 0
    )
    return {
        "passed": passed,
        "sketch_count": len(rows),
        "total_custom_planes": total_custom_planes,
        "total_nonproj_fixed_pts": total_nonproj_fixed,
        "total_nonzero_dof_sketches": total_nonzero_dof,
        "total_origin_dims": total_origin_dims,
        "total_unlinked_sketches": total_no_links,
        "sketches": rows,
    }


def _extract_interference_pairs(raw: Any) -> List[Dict[str, Any]]:
    item = raw[-1] if isinstance(raw, list) and raw else raw
    if isinstance(item, dict):
        if "results" in item and isinstance(item["results"], list) and item["results"]:
            item = item["results"][-1]
        if isinstance(item, dict) and "result" in item and isinstance(item["result"], dict):
            item = item["result"]
        return list(item.get("interferences") or item.get("pairs") or [])
    return []


def _is_focus_pair(pair: Dict[str, Any]) -> bool:
    for k in ("a", "b"):
        nm = str(pair.get(k, ""))
        if nm.startswith("P2_Focus_") or nm == "XL430_W250_T (3)":
            return True
    for k in ("a_part", "b_part"):
        c = str((pair.get(k) or {}).get("component", ""))
        if c.startswith("P2_Focus_") or "XL430_Focus" in c:
            return True
    return False


def _locate_or_build_skeleton(td_path: Path) -> Path:
    """Use `scans/analysis/_master_base_skeleton.sc` if present, else build fresh scratch skeleton in `td_path`."""
    candidates = [
        SC.REPO_ROOT / "scans" / "analysis" / "_master_base_skeleton.sc",
        SC.CAD_DIR / "archive" / "scratch_backups" / "_master_base_skeleton.sc",
    ]
    for c in candidates:
        if c.exists():
            print(f"  Using base skeleton: {c}", flush=True)
            return c
    from scripts import sc_build_master
    skel_tmp = td_path / "_scratch_base_skeleton.sc"
    print(f"  Building fresh temporary base skeleton -> {skel_tmp}", flush=True)
    SC.run_script(sc_build_master.build_base_skeleton_commands(), save_file=skel_tmp, param_check="strict", timeout=240)
    return skel_tmp


def main() -> None:
    print("=== Pass 4 Sketch-Hygiene + Associative Focus Verification Suite ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="p4_focus_test_") as td:
        td_path = Path(td)
        skel_sc = _locate_or_build_skeleton(td_path)
        master_sc = td_path / "focus_on_skeleton.sc"

        # [1/5] Build on base skeleton & verify 0 timeline errors
        print("\n[1/5] Building associative Focus components on base skeleton...", flush=True)
        SC.run_script(
            build_focus_mod_commands(),
            in_file=skel_sc,
            save_file=master_sc,
            param_check="strict",
            timeout=180,
        )
        ev = SC.eval_design(master_sc, timeout=180)
        tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
        bodies_by_name = {b["name"]: b for b in ev.get("bodies", [])}
        print(f"  Evaluated: total_bodies={len(bodies_by_name)}, timeline_errors={len(tl_errs)}", flush=True)
        assert not tl_errs, f"Timeline errors: {tl_errs}"
        for bn in (BODY_LEFT, BODY_RIGHT):
            assert bn in bodies_by_name and bodies_by_name[bn]["closed"], f"Missing or open body: {bn}"
            bb = bodies_by_name[bn]["bbox"]
            print(
                f"  {bn}: X=[{bb['min'][0]:.2f}, {bb['max'][0]:.2f}] "
                f"Y=[{bb['min'][1]:.2f}, {bb['max'][1]:.2f}] Z=[{bb['min'][2]:.2f}, {bb['max'][2]:.2f}]",
                flush=True,
            )

        # [2/5] Strict Sketch Hygiene Audit (`0` non-proj fixed pts, `0` DOF, `0` origin dims, `>=1` link on ALL sketches!)
        print("\n[2/5] Running Strict Sketch Hygiene Audit across ALL Focus sketches...", flush=True)
        hygiene = audit_focus_sketches(master_sc, ev)
        total_vis_dims = sum(r["visible_dims"] for r in hygiene["sketches"])
        total_proj_links = sum(r["projected_links"] for r in hygiene["sketches"])
        print(
            f"  HYGIENE SUMMARY: sketches={hygiene['sketch_count']} | visible_dims={total_vis_dims} | "
            f"proj_links={total_proj_links} | nonproj_fixed={hygiene['total_nonproj_fixed_pts']} | "
            f"nonzero_dof={hygiene['total_nonzero_dof_sketches']} | origin_dims={hygiene['total_origin_dims']} | "
            f"unlinked={hygiene['total_unlinked_sketches']} -> {'PASS' if hygiene['passed'] else 'FAIL'}",
            flush=True,
        )
        assert hygiene["passed"], f"Sketch Hygiene Audit FAILED: {hygiene}"
        # Cross-check with `@verifier`'s master `audit_sketch_hygiene()` directly!
        from scripts import sc_build_master
        v_aud = sc_build_master.audit_sketch_hygiene(master_sc, eval_data=ev, run_eval=False)
        focus_offenders = [o for o in v_aud.get("offenders", []) if o.get("component") in (BODY_LEFT, BODY_RIGHT)]
        print(f"  VERIFIER `audit_sketch_hygiene()` Focus offenders: {len(focus_offenders)}", flush=True)
        assert len(focus_offenders) == 0, f"Verifier sketch audit offenders: {focus_offenders}"

        # [3/5] Gate 6 Live `base_spine_width` Propagation (36 mm & 32 mm)
        print("\n[3/5] Gate 6 Live `base_spine_width` Propagation Test (36 mm & 32 mm)...", flush=True)
        gate6_results: Dict[str, Any] = {}
        for w_expr, exp_dx in [("36 mm", +1.0), ("32 mm", -1.0)]:
            r_g6 = SC.run_script(
                [
                    SC.cmd("parameters.change", name="base_spine_width", expression=w_expr),
                    SC.cmd("inspect.measure", bodies=[BODY_LEFT, BODY_RIGHT]),
                    SC.cmd("inspect.interference"),
                ],
                in_file=master_sc,
                results=True,
                param_check="strict",
                timeout=180,
            )
            m_map = {b["name"]: b["bbox"] for b in r_g6[-2]["bodies"]}
            infs = [p for p in _extract_interference_pairs(r_g6[-1]) if _is_focus_pair(p)]
            l_xmin = round(m_map[BODY_LEFT]["min"][0], 2)
            r_xmax = round(m_map[BODY_RIGHT]["max"][0], 2)
            exp_r_xmax = round(X_RIGHT_COLLAR + exp_dx, 2)
            ok = (abs(l_xmin - X_FLANGE_OUT) < 0.05) and (abs(r_xmax - exp_r_xmax) < 0.05) and (len(infs) == 0)
            gate6_results[w_expr] = {
                "left_flange_xmin": l_xmin,
                "right_collar_xmax": r_xmax,
                "expected_right_xmax": exp_r_xmax,
                "focus_collisions": len(infs),
                "passed": ok,
            }
            print(
                f"  base_spine_width={w_expr}: Left X_min={l_xmin} (fixed -66.50), "
                f"Right X_max={r_xmax} (exp {exp_r_xmax}), collisions={len(infs)} -> {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
            assert ok, f"Gate 6 failed at {w_expr}: {gate6_results[w_expr]} | infs={infs[:3]}"

        # [4/5] Upgraded 5-Check DFM Lint (BOTH Auto-Orientation AND `--bed-normal 0,0,1`)
        print("\n[4/5] Running Upgraded 5-Check `sc_dfm_lint.py` (Auto-Orientation + Bed-Normal 0,0,1)...", flush=True)
        DFM_DIR.mkdir(parents=True, exist_ok=True)
        dfm_auto_json = DFM_DIR / "p3_focus_dfm_auto.json"
        dfm_bed_json = DFM_DIR / "p3_focus_dfm.json"
        dfm_png = DFM_DIR / "p3_focus_dfm_summary.png"
        dfm_sheets = DFM_DIR / "sheets"

        p_auto = subprocess.run(
            [
                sys.executable, "-m", "scripts.sc_dfm_lint",
                str(master_sc),
                "--bodies", f"{BODY_LEFT},{BODY_RIGHT}",
                "--out-json", str(dfm_auto_json),
                "--no-fail-exit",
            ],
            capture_output=True, text=True, timeout=240,
        )
        print(p_auto.stdout.strip(), flush=True)
        assert p_auto.returncode == 0, f"sc_dfm_lint auto crashed: {p_auto.stderr[:400]}"
        dfm_auto = json.loads(dfm_auto_json.read_text(encoding="utf-8"))
        auto_tot = sum(sum(p.get("counts", {}).values()) for p in dfm_auto.get("parts", []))
        assert dfm_auto.get("overall_status") == "PASS" and auto_tot == 0, f"DFM auto failed: {dfm_auto.get('overall_status')} tot={auto_tot}"

        p_bed = subprocess.run(
            [
                sys.executable, "-m", "scripts.sc_dfm_lint",
                str(master_sc),
                "--bodies", f"{BODY_LEFT},{BODY_RIGHT}",
                "--bed-normal", "0,0,1",
                "--out-json", str(dfm_bed_json),
                "--out-png", str(dfm_png),
                "--out-dir", str(dfm_sheets),
                "--no-fail-exit",
            ],
            capture_output=True, text=True, timeout=240,
        )
        print(p_bed.stdout.strip(), flush=True)
        assert p_bed.returncode == 0, f"sc_dfm_lint bed crashed: {p_bed.stderr[:400]}"
        dfm_bed = json.loads(dfm_bed_json.read_text(encoding="utf-8"))
        bed_tot = sum(sum(p.get("counts", {}).values()) for p in dfm_bed.get("parts", []))
        assert dfm_bed.get("overall_status") == "PASS" and bed_tot == 0, f"DFM bed failed: {dfm_bed.get('overall_status')} tot={bed_tot}"

        # [5/5] Studio Renders + Metadata Update
        print("\n[5/5] Rendering Studio Visual Verification Views & Updating `p3_focus_meta.json`...", flush=True)
        render_dir = DFM_DIR / "renders"
        render_dir.mkdir(parents=True, exist_ok=True)
        for fname, tgt, az, el, dist in [
            ("01_rear_left_lighten.png", [-42.0, 112.0, 155.0], 145.0, 16.0, 135.0),
            ("03_right_collar_clean.png", [14.0, 96.0, 170.0], 42.0, 22.0, 115.0),
        ]:
            cam = {"target": tgt, "yaw": round(math.radians(az), 4), "pitch": round(math.radians(el), 4), "distance": float(dist)}
            out_png = render_dir / fname
            subprocess.run(
                [SC.SC_EXE, "snapshot", str(master_sc), "--out", str(out_png), "--width", "1280", "--height", "900",
                 "--camera", json.dumps(cam), "--no-grid", "--no-axes", "--quality", "fine"],
                check=True, capture_output=True, text=True, timeout=120,
            )
            print(f"  Rendered {out_png}", flush=True)

        # Preserve existing FEA & interference summaries if present, and update hygiene + DFM + Gate 6!
        meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.exists() else {}
        meta.update({
            "module": "Pass 4 Sketch-Hygiene Associative Top-Down Focus Sub-Assembly",
            "author": "frame-builder",
            "script": "scripts/sc_p3_focus_assoc.py",
            "export_fn": "build_focus_mod_commands",
            "components": [BODY_LEFT, BODY_RIGHT],
            "parts": {
                BODY_LEFT: {"color_rgb": COLOR_PLATE, "bbox": bodies_by_name[BODY_LEFT]["bbox"], "bed_normal": [0, 0, 1], "bed_plane_z": Z_TOP_BED},
                BODY_RIGHT: {"color_rgb": COLOR_CLAMP, "bbox": bodies_by_name[BODY_RIGHT]["bbox"], "bed_normal": [0, 0, 1], "bed_plane_z": Z_TOP_BED},
            },
            "sketch_hygiene": hygiene,
            "gate6_live_base_edit": gate6_results,
            "dfm_auto_summary": {"overall_status": dfm_auto.get("overall_status"), "total_defects": auto_tot},
            "dfm_summary": {
                "overall_status": dfm_bed.get("overall_status"),
                "total_defects": bed_tot,
                "part_defects": {p["body"]: p.get("defects", []) for p in dfm_bed.get("parts", [])},
            },
        })
        META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"\nALL 5 STAGES PASSED 100%! Updated {META_JSON}", flush=True)


if __name__ == "__main__":
    main()
