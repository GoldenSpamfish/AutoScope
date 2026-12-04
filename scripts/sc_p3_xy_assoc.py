"""Pass 3 Associative Top-Down 4-Part XY System (`scripts/sc_p3_xy_assoc.py`).

Exports `build_xy_mod_commands() -> List[SC.Cmd]` for stitching into ONE single top-down
editable multi-component SolidCraft master file (`cad/microscope_motorized_master.sc`),
creating 4 clean native components under `parent=0` and reactivating root (`0`):
  1. `P2_XY_OpenDeck_Carrier` (Forest/Teal-Slate `[42, 108, 102]`):
     - Flat `Z = 124.20 mm` underside (`+0.65 mm` clear above `UpperY_Gear` & `PinionY` `Z_max = 123.55` -> `0.0%` overhang!)
     - Stage pad & positive **Bay 1 & Bay 2 underside pocket keys (`Z = [132.80, 143.30]`)** attached directly to live
       `Stage_Y_Table` bottom face (`idx=31`) via `sketch.project` + explicit visible `print_clearance` dimensions!
     - Onshape-`Lighten` parallel-border CNC top cantilever pockets (`4.5 mm` constant borders + `4.0 mm` transverse rib).
  2. `P2_XY_FrontRight_Saddle` (Sage `[68, 140, 130]`):
     - Attached directly to live `Stage_Y_Table` top face (`idx=41`), projecting Front & Right stage edges.
     - Dual Front + Right-Rear positive over-stage top grab lips (`Z = [150.20, 155.00]`) with live `clamp_seam_gap = 2.20 mm` pinch seam (`Z = [131.30, 133.50]`).
     - Native rolling `R1.8` channel step fillets + continuous `tangent_chain=True` `0.45 mm` exterior chamfers.
     - Onshape-`Lighten` constant `4.5 mm` border CNC side pocket on `+X` cheek.
  3. `P2_XY_ServoY_Mount` (Bolt-On Open Servo-Y Shelf, Teal `[48, 118, 110]`):
     - Attached directly to `P2_XY_OpenDeck_Carrier` underside (`Z = 124.20 mm`); flat `Z = 106.10 mm` print bed (`0.0%` overhang!).
     - Open Servo-Y shelf + Front Flange + Right Portal Wall + Mid-Span Cross-Bridge (`+1.20 mm` clear of `PinionY`, `10.7 mm` open bench driver slot).
     - Slides straight `+Y` (pure radial herringbone mesh) into `UpperY_Gear`; bolts to `Carrier` via `3x M3x20 SHCS` from open `-Z`.
  4. `P2_XY_ServoX_Wing` (Bolt-On Closed-Portal Open O-Frame, Teal-Slate `[52, 124, 116]`):
     - Attached directly to `P2_XY_OpenDeck_Carrier` outer `+X = 93.50` face; top at `Z = 124.20 mm` (`TopRightTie` `9.2 mm` tall -> `+5.50 mm` lift clear over `XL430_XY_X`).
     - Matched `R3.0 mm` vertical outer corners across ALL mating seams (`Carrier <-> Saddle <-> ServoY_Mount <-> ServoX_Wing`).
     - Onshape-`Lighten` dual-bay CNC rear spine pocket (`4.5 mm` constant borders + `4.0 mm` central rib, `<= 12 mm` bridge).

SKETCH HYGIENE GUARANTEE (ALL 37 XY Sketches):
  - ZERO hidden `fixed: true` point locks (never string coordinate expressions in `p0`/`p1`/`center`, never `sketch.constraint.fix`, never `sketch.offset`!).
  - ZERO world-origin dimensions — EVERY single sketch is `dof == 0` with explicit visible `sketch.dimension` / `collinear` / `coincident` constraints measured from **projected parent edges** (`Stage_Y_Table`, `P2_XY_OpenDeck_Carrier`, `P2_XY_FrontRight_Saddle`, `P2_XY_ServoX_Wing`, `XL430_W250_T`)!

Run self-test:
  C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -u -m scripts.sc_p3_xy_assoc
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scripts import sc_helpers as SC

# Paths (never write scratch skeletons into top-level `cad/`!)
ANALYSIS_DIR = SC.REPO_ROOT / "scans" / "analysis"
META_JSON = ANALYSIS_DIR / "p3_xy_meta.json"
CHECK_DIR = ANALYSIS_DIR / "p3_xy_check"
DFM_DIR = ANALYSIS_DIR / "p3_xy_dfm"

# Pass 3 Palette
COLOR_CARRIER = [42, 108, 102]
COLOR_SERVOY = [48, 118, 110]
COLOR_WING = [52, 124, 116]
COLOR_SADDLE = [68, 140, 130]

# Exact Concept 2 Shared Coordinates
KX, KY = 45.5, 24.5
XY_C = 32.0
SY_X, SY_Y, SY_Z0 = KX, KY - XY_C, 89.00          # (45.5, -7.5, 89.00), horn +Z at Z=109.90
SX_X, SX_Y, SX_Z0 = KX + XY_C, KY, 92.50          # (77.5, 24.5, 92.50), horn -Z at Z=71.60

MAT_SERVO_Y = [1.0, 0.0, 0.0, SY_X, 0.0, 1.0, 0.0, SY_Y, 0.0, 0.0, 1.0, SY_Z0]
MAT_SERVO_X = [-1.0, 0.0, 0.0, SX_X, 0.0, 1.0, 0.0, SX_Y, 0.0, 0.0, -1.0, SX_Z0]

# Verified Live `Stage_Y_Table` Face & Unchamfered Edge Refs (100% index-independent & stable across Gate 6!)
STAGE_BOT_FACE = {"face": [27.652, -51.376, 133.0]}
STAGE_TOP_FACE = {"face": [43.088, -5.293, 150.0]}
EDGE_STAGE_FRONT = {"edge": [0.0, -55.5, 150.0], "body": "Stage_Y_Table"}     # Y = -55.50 (fixed)
EDGE_STAGE_RIGHT = {"edge": [61.0, 0.0, 150.0], "body": "Stage_Y_Table"}      # X = 61.00 -> 62.00 (LIVE!)
EDGE_BAY1_LEFT   = {"edge": [32.79, -35.0, 133.0], "body": "Stage_Y_Table"}   # X = 32.79 (fixed!)
EDGE_STAGE_REAR  = {"edge": [0.0, 54.5, 150.0], "body": "Stage_Y_Table"}      # Y = +54.50 (fixed)
BAY1_CEIL_REF    = {"face": [39.585, -30.495, 145.0], "body": "Stage_Y_Table"}
BAY2_CEIL_REF    = {"face": [39.98, 0.61, 145.0], "body": "Stage_Y_Table"}

# Live XL430 Horn Boss Faces (project center `p1` at exact servo axis!)
FACE_SY_HORN = {"face": [45.5, -7.5, 109.9], "body": "XL430_W250_T"}
FACE_SX_HORN = {"face": [77.5, 24.5, 71.6], "body": "XL430_W250_T (2)"}

# Nominal datum constants (for metadata & 3D edge picks)
Z_CARRIER_BOT = 124.20
Z_CLAMP_TOP = 131.30       # 150 - 17 - 1.70
Z_STAGEPAD_TOP = 132.80    # 150 - 17 - 0.20 (+0.11 mm exact radial clear on R0.50 Bay 1/2 key roots!)
Z_WINGPAD_TOP = 132.85     # Fixed WingPad top face (outside stage)
Z_SADDLE_BOT = 133.50      # 131.30 + 2.20 (`clamp_seam_gap`)
Z_SADDLE_CHAN = 149.50     # 150 - 0.50
Z_SADDLE_TOP = 155.00
Z_SERVOY_BOT = 106.10
Z_SERVOY_SHELF = 109.70
Z_SERVOY_CB_SEAT = 110.80  # 4.70 mm deep CB from Z=106.10 -> M3x20 ends at Z=130.80 < 131.30!

# Nominal bolt tables (for metadata & FEA/Planner manifests)
CLAMP_BOLTS_XY: List[Dict[str, Any]] = [
    {"name": "XY_Clamp_M3_FrontL", "x": 34.0, "y": -61.0, "z_top": 155.0, "z_seat": 150.5, "shaft_len": 30.0},
    {"name": "XY_Clamp_M3_FrontR", "x": 54.0, "y": -61.0, "z_top": 155.0, "z_seat": 150.5, "shaft_len": 30.0},
    {"name": "XY_Clamp_M3_RightF", "x": 66.6, "y": -48.5, "z_top": 155.0, "z_seat": 150.5, "shaft_len": 30.0},
    {"name": "XY_Clamp_M3_RightR", "x": 66.6, "y": -4.0,  "z_top": 155.0, "z_seat": 150.5, "shaft_len": 30.0},
]

SERVOY_BOLTS_XY: List[Dict[str, Any]] = [
    {"name": "XY_ServoY_M3_FrontL", "x": 34.0, "y": -52.0, "z_bot": 106.10, "z_seat": 110.80, "shaft_len": 20.0},
    {"name": "XY_ServoY_M3_FrontR", "x": 54.0, "y": -52.0, "z_bot": 106.10, "z_seat": 110.80, "shaft_len": 20.0},
    {"name": "XY_ServoY_M3_SideR",  "x": 69.2, "y": -31.5, "z_bot": 106.10, "z_seat": 110.80, "shaft_len": 20.0},
]

WING_BOLTS_XY: List[Dict[str, Any]] = [
    {"name": "XY_Wing_M3_RearL", "x": 71.5, "y": 49.3,  "z_top": 132.85, "z_seat": 129.40, "shaft_len": 20.0},
    {"name": "XY_Wing_M3_RearR", "x": 86.5, "y": 49.3,  "z_top": 132.85, "z_seat": 129.40, "shaft_len": 20.0},
    {"name": "XY_Wing_M3_Front", "x": 85.5, "y": -18.5, "z_top": 132.85, "z_seat": 129.40, "shaft_len": 20.0},
]

SERVO_Y_M25_XY = [(SY_X - 11.0, SY_Y - 32.0), (SY_X + 11.0, SY_Y - 32.0), (SY_X - 11.0, SY_Y + 8.0), (SY_X + 11.0, SY_Y + 8.0)]
SERVO_X_M25_XY = [(SX_X - 11.0, SX_Y - 32.0), (SX_X + 11.0, SX_Y - 32.0), (SX_X - 11.0, SX_Y + 8.0), (SX_X + 11.0, SX_Y + 8.0)]
PINION_Y_M2_XY = [(SY_X, SY_Y + 8.0), (SY_X, SY_Y - 8.0), (SY_X - 8.0, SY_Y), (SY_X + 8.0, SY_Y)]


def _fmt_expr(v: Any) -> str:
    if isinstance(v, str):
        return v
    return f"{float(v):.4f} mm"


def _constrain_side(cmds: List[SC.Cmd], side_id: str, spec: Tuple[str, Any]) -> None:
    """Constrain one rectangle side (`side_id`) to a projected reference line (`collinear` if 0, else visible `sketch.dimension`).

    `spec` is `(ref_line_id, value)` where:
      - `value is None` or `value == 0` -> `sketch.constraint.collinear(a=ref_line_id, b=side_id)`
      - `ref_line_id == "len"` -> `sketch.dimension(entities=[side_id], value=value)` (direct side length)
      - otherwise -> `sketch.dimension(entities=[ref_line_id, side_id], value=value)` (parallel distance from projected line!)
    """
    ref_id, val = spec
    if val is None or val == 0 or val == 0.0:
        cmds.append(SC.cmd("sketch.constraint.collinear", a=ref_id, b=side_id))
    elif ref_id == "len":
        cmds.append(SC.cmd("sketch.dimension", entities=[side_id], value=_fmt_expr(val)))
    else:
        cmds.append(SC.cmd("sketch.dimension", entities=[ref_id, side_id], value=_fmt_expr(val)))


def _add_rect_anchored(
    cmds: List[SC.Cmd],
    name: str,
    plane: Any,
    proj_refs: List[Dict[str, Any]],
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    *,
    bot: Tuple[str, Any],
    right: Tuple[str, Any],
    top: Tuple[str, Any],
    left: Tuple[str, Any],
    dist_expr: Any,
    offset: Optional[str] = None,
    direction: str = "positive",
    op: str = "join",
    body: str,
    feats: List[str],
    line_start: Optional[int] = None,
) -> None:
    """Create a 100% zero-fixed-point, `dof==0` rectangle sketch anchored to projected parent edges and extrude it."""
    sk, ex = f"{name}_Sk", f"{name}_Ext"
    sk_params: Dict[str, Any] = {"plane": plane, "name": sk}
    if offset is not None:
        sk_params["offset"] = offset
    if isinstance(plane, dict) and "face" in plane:
        sk_params["activate_part"] = False
        sk_params["project_edges"] = False
    cmds.append(SC.cmd("sketch.create", **sk_params))
    cmds.append(SC.cmd("sketch.project", refs=proj_refs, construction=True, projection_link=True))

    # Each projected straight edge/face adds 1 line (`l1..lN`); rectangle creates l{k}(bot), l{k+1}(right), l{k+2}(top), l{k+3}(left).
    k = line_start if line_start is not None else (len(proj_refs) + 1)
    l_bot, l_right, l_top, l_left = f"l{k}", f"l{k+1}", f"l{k+2}", f"l{k+3}"
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[float(p0[0]), float(p0[1])], p1=[float(p1[0]), float(p1[1])]))
    _constrain_side(cmds, l_bot, bot)
    _constrain_side(cmds, l_right, right)
    _constrain_side(cmds, l_top, top)
    _constrain_side(cmds, l_left, left)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=_fmt_expr(dist_expr),
            direction=direction,
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        )
    )
    feats.extend([sk, ex])


def _cnc_pocket_anchored(
    cmds: List[SC.Cmd],
    name: str,
    plane: Any,
    proj_refs: List[Dict[str, Any]],
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    *,
    bot: Tuple[str, Any],
    right: Tuple[str, Any],
    top: Tuple[str, Any],
    left: Tuple[str, Any],
    corner_r: float,
    depth: float,
    body: str,
    feats: List[str],
    floor_pt: List[float],
    rim_pt: List[float],
    direction: str = "negative",
    floor_r: float = 1.2,
    rim_chamfer: float = 0.45,
) -> None:
    """Onshape-`Lighten` CNC pocket anchored strictly to projected parent face edges (`0` fixed pts, `dof==0`, `0` origin dims!)."""
    sk, ex = f"{name}_Sk", f"{name}_Cut"
    sk_params: Dict[str, Any] = {"plane": plane, "name": sk}
    if isinstance(plane, dict) and "face" in plane:
        sk_params["activate_part"] = False
        sk_params["project_edges"] = False
    cmds.append(SC.cmd("sketch.create", **sk_params))
    cmds.append(SC.cmd("sketch.project", refs=proj_refs, construction=True, projection_link=True))

    k = len(proj_refs) + 1
    p_start = 2 * len(proj_refs) + 1
    l_bot, l_right, l_top, l_left = f"l{k}", f"l{k+1}", f"l{k+2}", f"l{k+3}"
    pts_ids = [f"p{p_start}", f"p{p_start+1}", f"p{p_start+2}", f"p{p_start+3}"]

    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[float(p0[0]), float(p0[1])], p1=[float(p1[0]), float(p1[1])]))
    _constrain_side(cmds, l_bot, bot)
    _constrain_side(cmds, l_right, right)
    _constrain_side(cmds, l_top, top)
    _constrain_side(cmds, l_left, left)
    cmds.append(SC.cmd("sketch.fillet", points=pts_ids, radius=f"{corner_r:.2f} mm"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=f"{depth:.4f} mm",
            direction=direction,
            operation="cut",
            targets=[body],
            name=ex,
        )
    )
    feats.extend([sk, ex])
    if floor_r > 0:
        ff = f"{name}_FloorFillet"
        cmds.append(SC.cmd("solid.fillet", body=body, radius=f"{floor_r:.4f} mm", corner="rolling",
                           tangent_chain=True, edges=[floor_pt], name=ff))
        feats.append(ff)
    if rim_chamfer > 0:
        rc = f"{name}_RimChamfer"
        cmds.append(SC.cmd("solid.chamfer", body=body, distance=f"{rim_chamfer:.4f} mm",
                           tangent_chain=True, edges=[rim_pt], name=rc))
        feats.append(rc)


def _cut_clamp_4holes(
    cmds: List[SC.Cmd],
    name: str,
    z_plane: float,
    dia_num: float,
    dia_expr: str,
    depth_expr: str,
    *,
    direction: str,
    body: str,
    feats: List[str],
    plane: Any = "XY",
    offset: Optional[str] = None,
) -> None:
    """Cut the 4 XY Clamp M3 holes (`FrontL/R`, `RightF/R`) anchored to projected Stage_Y edges (`0` fixed pts, `dof==0`)."""
    sk, ex = f"{name}_Sk", f"{name}_Cut"
    sk_params: Dict[str, Any] = {"plane": plane, "name": sk}
    sk_params["offset"] = offset if offset is not None else _fmt_expr(z_plane)
    if isinstance(plane, dict) and "face" in plane:
        sk_params["activate_part"] = False
        sk_params["project_edges"] = False
    cmds.append(SC.cmd("sketch.create", **sk_params))
    # l1: Stage Front Y=-55.5, l2: Stage Right X=61.0 (LIVE!), l3: Bay1 Left X=32.79 (fixed!)
    cmds.append(SC.cmd("sketch.project", refs=[EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
                       construction=True, projection_link=True))
    cmds.append(SC.cmd("sketch.circle.center", center=[34.0, -61.0], diameter=float(dia_num)))   # c1 FrontL
    cmds.append(SC.cmd("sketch.circle.center", center=[54.0, -61.0], diameter=float(dia_num)))   # c2 FrontR
    cmds.append(SC.cmd("sketch.circle.center", center=[66.6, -48.5], diameter=float(dia_num)))   # c3 RightF
    cmds.append(SC.cmd("sketch.circle.center", center=[66.6, -4.0],  diameter=float(dia_num)))   # c4 RightR
    cmds.append(SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value=dia_expr))
    cmds.append(SC.cmd("sketch.constraint.equal", curves=["c1", "c2", "c3", "c4"]))
    # Front pair: anchored to Bay1 Left (`l3`) & Stage Front (`l1`) + horizontal alignment & 20.0 mm pitch
    cmds.append(SC.cmd("sketch.dimension", entities=["l3", "c1.center"], value="1.21 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "c1.center"], value="5.5 mm"))
    cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", points=["c1.center", "c2.center"], mode="horizontal"))
    cmds.append(SC.cmd("sketch.dimension", entities=["c1.center", "c2.center"], type="distance_x", value="20.0 mm"))
    # Right pair: anchored to LIVE Stage Right (`l2`, tracks base_stage_width!) & Stage Front (`l1`) + vertical alignment & 44.5 mm pitch
    cmds.append(SC.cmd("sketch.dimension", entities=["l2", "c3.center"], value="5.6 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "c3.center"], value="7.0 mm"))
    cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", points=["c3.center", "c4.center"], mode="vertical"))
    cmds.append(SC.cmd("sketch.dimension", entities=["c3.center", "c4.center"], type="distance_y", value="44.5 mm"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance=depth_expr, direction=direction, operation="cut", targets=[body], name=ex))
    feats.extend([sk, ex])


def _cut_servoy_3holes(
    cmds: List[SC.Cmd],
    name: str,
    z_plane: float,
    dia_num: float,
    dia_expr: str,
    depth_expr: str,
    *,
    direction: str,
    body: str,
    feats: List[str],
) -> None:
    """Cut the 3 Servo-Y Mount M3 holes (`FrontL/R`, `SideR`) anchored to projected Stage_Y edges (`0` fixed pts, `dof==0`)."""
    sk, ex = f"{name}_Sk", f"{name}_Cut"
    cmds.append(SC.cmd("sketch.create", plane="XY", offset=_fmt_expr(z_plane), name=sk))
    cmds.append(SC.cmd("sketch.project", refs=[EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
                       construction=True, projection_link=True))
    cmds.append(SC.cmd("sketch.circle.center", center=[34.0, -52.0], diameter=float(dia_num)))   # c1 FrontL
    cmds.append(SC.cmd("sketch.circle.center", center=[54.0, -52.0], diameter=float(dia_num)))   # c2 FrontR
    cmds.append(SC.cmd("sketch.circle.center", center=[69.2, -31.5], diameter=float(dia_num)))   # c3 SideR (LIVE!)
    cmds.append(SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value=dia_expr))
    cmds.append(SC.cmd("sketch.constraint.equal", curves=["c1", "c2", "c3"]))
    cmds.append(SC.cmd("sketch.dimension", entities=["l3", "c1.center"], value="1.21 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "c1.center"], value="3.5 mm"))
    cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", points=["c1.center", "c2.center"], mode="horizontal"))
    cmds.append(SC.cmd("sketch.dimension", entities=["c1.center", "c2.center"], type="distance_x", value="20.0 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l2", "c3.center"], value="8.2 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "c3.center"], value="24.0 mm"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance=depth_expr, direction=direction, operation="cut", targets=[body], name=ex))
    feats.extend([sk, ex])


def _cut_wing_3holes(
    cmds: List[SC.Cmd],
    name: str,
    z_plane: float,
    dia_num: float,
    dia_expr: str,
    depth_expr: str,
    *,
    direction: str,
    body: str,
    feats: List[str],
    ref_right: Dict[str, Any],
    ref_front: Dict[str, Any],
    ref_rear: Dict[str, Any],
) -> None:
    """Cut the 3 Portal Wing M3 holes anchored to projected outer Wing/Carrier edges (`0` fixed pts, `dof==0`)."""
    sk, ex = f"{name}_Sk", f"{name}_Cut"
    cmds.append(SC.cmd("sketch.create", plane="XY", offset=_fmt_expr(z_plane), name=sk))
    # l1: right X=93.5, l2: front Y=-25.0, l3: rear Y=54.5
    cmds.append(SC.cmd("sketch.project", refs=[ref_right, ref_front, ref_rear], construction=True, projection_link=True))
    cmds.append(SC.cmd("sketch.circle.center", center=[71.5, 49.3],  diameter=float(dia_num)))   # c1 RearL
    cmds.append(SC.cmd("sketch.circle.center", center=[86.5, 49.3],  diameter=float(dia_num)))   # c2 RearR
    cmds.append(SC.cmd("sketch.circle.center", center=[85.5, -18.5], diameter=float(dia_num)))   # c3 Front
    cmds.append(SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value=dia_expr))
    cmds.append(SC.cmd("sketch.constraint.equal", curves=["c1", "c2", "c3"]))
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "c2.center"], value="7.0 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l3", "c2.center"], value="5.2 mm"))
    cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", points=["c1.center", "c2.center"], mode="horizontal"))
    cmds.append(SC.cmd("sketch.dimension", entities=["c1.center", "c2.center"], type="distance_x", value="15.0 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "c3.center"], value="8.0 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l2", "c3.center"], value="6.5 mm"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance=depth_expr, direction=direction, operation="cut", targets=[body], name=ex))
    feats.extend([sk, ex])


def _cut_xl430_mounts(
    cmds: List[SC.Cmd],
    prefix: str,
    horn_face_ref: Dict[str, Any],
    cx: float,
    cy: float,
    z_plane: float,
    *,
    body: str,
    feats: List[str],
) -> None:
    """Cut concentric `Ø21.0 mm` horn bore + 4x `Ø3.05 mm` M2.5 mount bores anchored to live projected XL430 horn center `p1`."""
    # 1. Concentric Ø21.0 mm Horn Bore
    sk_h, ex_h = f"{prefix}_HornBore_Sk", f"{prefix}_HornBore_Cut"
    cmds.append(SC.cmd("sketch.create", plane="XY", offset=_fmt_expr(z_plane), name=sk_h))
    cmds.append(SC.cmd("sketch.project", refs=[horn_face_ref], construction=True, projection_link=True))
    cmds.append(SC.cmd("sketch.circle.center", center="p1", diameter=21.0))
    cmds.append(SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="21.0 mm"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="4.8 mm", direction="positive", operation="cut", targets=[body], name=ex_h))
    feats.extend([sk_h, ex_h])

    # 2. 4x Ø3.05 mm M2.5 Bores anchored to projected horn center `p1` (11 mm X, 32 mm front / 8 mm rear!)
    sk_m, ex_m = f"{prefix}_M25_Bores_Sk", f"{prefix}_M25_Bores_Cut"
    cmds.append(SC.cmd("sketch.create", plane="XY", offset=_fmt_expr(z_plane), name=sk_m))
    cmds.append(SC.cmd("sketch.project", refs=[horn_face_ref], construction=True, projection_link=True))
    cmds.append(SC.cmd("sketch.circle.center", center=[cx - 11.0, cy - 32.0], diameter=3.05))  # c1 FL
    cmds.append(SC.cmd("sketch.circle.center", center=[cx + 11.0, cy - 32.0], diameter=3.05))  # c2 FR
    cmds.append(SC.cmd("sketch.circle.center", center=[cx - 11.0, cy + 8.0],  diameter=3.05))  # c3 RL
    cmds.append(SC.cmd("sketch.circle.center", center=[cx + 11.0, cy + 8.0],  diameter=3.05))  # c4 RR
    cmds.append(SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="3.05 mm"))
    cmds.append(SC.cmd("sketch.constraint.equal", curves=["c1", "c2", "c3", "c4"]))
    cmds.append(SC.cmd("sketch.dimension", entities=["p1", "c1.center"], type="distance_x", value="11.0 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["p1", "c1.center"], type="distance_y", value="32.0 mm"))
    cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", points=["c1.center", "c2.center"], mode="horizontal"))
    cmds.append(SC.cmd("sketch.dimension", entities=["c1.center", "c2.center"], type="distance_x", value="22.0 mm"))
    cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", points=["c1.center", "c3.center"], mode="vertical"))
    cmds.append(SC.cmd("sketch.dimension", entities=["p1", "c3.center"], type="distance_y", value="8.0 mm"))
    cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", points=["c3.center", "c4.center"], mode="horizontal"))
    cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", points=["c2.center", "c4.center"], mode="vertical"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="4.8 mm", direction="positive", operation="cut", targets=[body], name=ex_m))
    feats.extend([sk_m, ex_m])


# ==============================================================================
# COMPONENT 1: `P2_XY_OpenDeck_Carrier`
# ==============================================================================

def _build_carrier_commands() -> List[SC.Cmd]:
    body = "P2_XY_OpenDeck_Carrier"
    cmds: List[SC.Cmd] = [
        SC.cmd("component.create", name=body, parent=0, grounded=False, activate=True),
    ]

    # Live Z height expression anchored to fixed gear-clearance datum Z=124.20!
    h_clamp = "150 mm - base_stage_thickness - 1.7 mm - 124.2 mm"    # 7.10 mm nominal -> 5.10 mm @ thickness=19

    # ------------------------------------------------------------------
    # Folder 1: Associative Open Deck & CNC Pockets (ALL projected-edge dimensioned, 0 fixed pts!)
    # ------------------------------------------------------------------
    f_deck: List[str] = []

    # 1a. Front + Under-Stage Deck Core (`Z = [124.20, 131.30]`, live-linked to Stage Front, LIVE Stage Right, & Bay 1 Left!)
    _add_rect_anchored(
        cmds, "Carrier_FrontCore", "XY",
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
        (28.0, -67.2), (74.5, 11.5),
        bot=("l1", "11.7 mm"), right=("l2", "13.5 mm"), top=("l1", "67.0 mm"), left=("l3", "4.79 mm"),
        offset=_fmt_expr(Z_CARRIER_BOT), dist_expr=h_clamp,
        op="new", body=body, feats=f_deck,
    )
    # 1b. Ear & Rear-Saddle Bridges (`Z = [124.20, 131.30]`, connect FrontCore to WingPad under Saddle seam!)
    _add_rect_anchored(
        cmds, "Carrier_EarBridge", "XY",
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
        (73.0, -25.0), (79.0, 15.5),
        bot=("l1", "30.5 mm"), right=("l3", "46.21 mm"), top=("l1", "71.0 mm"), left=("l2", "12.0 mm"),
        offset=_fmt_expr(Z_CARRIER_BOT), dist_expr=h_clamp,
        op="join", body=body, feats=f_deck,
    )
    _add_rect_anchored(
        cmds, "Carrier_RearBridge", "XY",
        [EDGE_STAGE_FRONT, EDGE_BAY1_LEFT],
        (63.0, 10.5), (79.0, 15.5),
        bot=("l1", "66.0 mm"), right=("len", "5.0 mm"), top=("l1", "71.0 mm"), left=("l2", "30.21 mm"),
        offset=_fmt_expr(Z_CARRIER_BOT), dist_expr=h_clamp,
        op="join", body=body, feats=f_deck,
    )
    # Wait: in RearBridge, `bot` & `top` are BOTH constrained to `l1`, so `right` should NOT be `len` of vertical side (`5.0 mm` redundant with top-bot)!
    # Replace RearBridge `right` with `("l2", "46.21 mm")` right below!
    cmds.pop(); cmds.pop(); cmds.pop(); cmds.pop(); cmds.pop(); cmds.pop(); cmds.pop(); cmds.pop(); cmds.pop()
    f_deck.pop(); f_deck.pop()
    _add_rect_anchored(
        cmds, "Carrier_RearBridge", "XY",
        [EDGE_STAGE_FRONT, EDGE_BAY1_LEFT],
        (63.0, 10.5), (79.0, 15.5),
        bot=("l1", "66.0 mm"), right=("l2", "46.21 mm"), top=("l1", "71.0 mm"), left=("l2", "30.21 mm"),
        offset=_fmt_expr(Z_CARRIER_BOT), dist_expr=h_clamp,
        op="join", body=body, feats=f_deck,
    )

    # 1c. Raised Portal Wing Mounting Deck (`Z = [124.20, 132.85]`, 8.65 mm monolithic thickness, clear of Saddle & Stage!)
    _add_rect_anchored(
        cmds, "Carrier_WingEar", "XY",
        [EDGE_STAGE_FRONT, EDGE_BAY1_LEFT, EDGE_STAGE_REAR],
        (77.5, -25.0), (93.5, 54.5),
        bot=("l1", "30.5 mm"), right=("l2", "60.71 mm"), top=("l3", 0), left=("l2", "44.71 mm"),
        offset=_fmt_expr(Z_CARRIER_BOT), dist_expr="8.65 mm",
        op="join", body=body, feats=f_deck,
    )
    _add_rect_anchored(
        cmds, "Carrier_WingRear", "XY",
        [EDGE_STAGE_FRONT, EDGE_BAY1_LEFT, EDGE_STAGE_REAR],
        (63.0, 15.0), (78.5, 54.5),
        bot=("l1", "70.5 mm"), right=("l2", "45.71 mm"), top=("l3", 0), left=("l2", "30.21 mm"),
        offset=_fmt_expr(Z_CARRIER_BOT), dist_expr="8.65 mm",
        op="join", body=body, feats=f_deck,
    )

    # 1d. Live Face-Attached Stage-Underside Mating Pad (sketched DIRECTLY on `Stage_Y_Table` bottom face `idx=31`!)
    #     On `idx=31` (`n=[0,0,-1]`, `offset=0.20 mm` -> Z=132.80): local `u = +X`, `v = -Y`!
    #     `l1` (Stage Front) is at `v=+55.5`, `l2` (Stage Right) is at `u=61.0` (LIVE!), `l3` (Bay1 Left) is at `u=32.79`.
    _add_rect_anchored(
        cmds, "Carrier_StagePad", STAGE_BOT_FACE,
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
        (28.0, -8.8), (61.0, 55.5),
        bot=("l1", "64.3 mm"), right=("l2", 0), top=("l1", 0), left=("l3", "4.79 mm"),
        offset="0.20 mm", dist_expr="1.85 mm", direction="positive",
        op="join", body=body, feats=f_deck,
    )

    # 1e. Matched Vertical Corner Fillets FIRST (`R3.0 mm` on ALL outer corners matching Saddle, ServoY_Mount & ServoX_Wing!)
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="3.0 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [28.0, -67.2, 127.7],
                [74.5, -67.2, 127.7],
                [93.5, -25.0, 128.5],
                [93.5, 54.5, 128.5],
                [63.0, 54.5, 128.5],
            ],
            name="Carrier_OuterVert_R3",
        )
    )
    # Inner vertical concave corners + isolated rear-left (28, 11.5) + StagePad & WingPad vertical corners (`fit="reduce"`!)
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="1.5 mm",
            fit="reduce",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [28.0, 11.5, 127.7],
                [74.5, -25.0, 127.7],
                [63.0, 11.5, 127.7],
                [61.0, -55.5, 132.1],
                [61.0, 8.8, 132.1],
                [77.5, -25.0, 132.1],
                [77.5, 15.0, 132.1],
                [63.0, 15.0, 132.1],
            ],
            name="Carrier_StepVert_R15",
        )
    )
    f_deck.extend(["Carrier_OuterVert_R3", "Carrier_StepVert_R15"])

    # 1f. Onshape-`Lighten` Parallel-Border CNC Top Cantilever Pockets (anchored to Carrier's OWN WingPad edges — 4.5 mm borders!)
    #     Project unchamfered WingPad perimeter edges on Z=132.85 BEFORE chamfers!
    wing_top_face = {"face": [85.0, 28.0, Z_WINGPAD_TOP]}
    e_wp_ear_l  = {"edge": [77.5, -5.0, Z_WINGPAD_TOP], "body": body}
    e_wp_right  = {"edge": [93.5, 14.0, Z_WINGPAD_TOP], "body": body}
    e_wp_front  = {"edge": [85.5, -25.0, Z_WINGPAD_TOP], "body": body}
    e_wp_step_y = {"edge": [70.0, 15.0, Z_WINGPAD_TOP], "body": body}
    e_wp_rear_l = {"edge": [63.0, 35.0, Z_WINGPAD_TOP], "body": body}
    e_wp_rear   = {"edge": [78.0, 54.5, Z_WINGPAD_TOP], "body": body}

    _cnc_pocket_anchored(
        cmds, "CNC_WingFrontSlot", wing_top_face,
        [e_wp_ear_l, e_wp_right, e_wp_front, e_wp_step_y],  # l1=77.5, l2=93.5, l3=-25.0, l4=15.0
        (82.0, -10.5), (89.0, 15.5),
        bot=("l3", "14.5 mm"), right=("l2", "4.5 mm"), top=("l4", "0.5 mm"), left=("l1", "4.5 mm"),
        corner_r=2.8, depth=2.6, body=body, feats=f_deck,
        floor_pt=[85.5, -10.5, Z_WINGPAD_TOP - 2.6], rim_pt=[85.5, -10.5, Z_WINGPAD_TOP],
    )
    _cnc_pocket_anchored(
        cmds, "CNC_WingRearBay", wing_top_face,
        [e_wp_rear_l, e_wp_right, e_wp_step_y, e_wp_rear],  # l1=63.0, l2=93.5, l3=15.0, l4=54.5
        (67.5, 19.5), (89.0, 41.2),
        bot=("l3", "4.5 mm"), right=("l2", "4.5 mm"), top=("l4", "13.3 mm"), left=("l1", "4.5 mm"),
        corner_r=3.5, depth=2.6, body=body, feats=f_deck,
        floor_pt=[78.25, 19.5, Z_WINGPAD_TOP - 2.6], rim_pt=[78.25, 19.5, Z_WINGPAD_TOP],
    )

    cmds.append(SC.group_timeline("Associative Open Deck & CNC Pockets", features=f_deck))

    # ------------------------------------------------------------------
    # Folder 2: Associative Bay 1 & Bay 2 Underside Stage Pocket Keys (0 fixed pts — explicit `print_clearance` dims!)
    # ------------------------------------------------------------------
    f_keys: List[str] = []
    cmds.append(
        SC.cmd(
            "sketch.create",
            plane=STAGE_BOT_FACE,
            offset="0.20 mm",
            activate_part=False,
            project_edges=False,
            name="Carrier_BayKeys_Sk",
        )
    )
    # Project Bay 1 (l1..l4) & Bay 2 (l5..l8) exact inner pocket walls directly from live Stage_Y_Table!
    # Verified edge coords on idx=31 (local u=+X, v=-Y):
    #   Bay 1: l1=[32.79,23.7]->[32.79,47.2] (left X=32.79), l2=[32.79,47.2]->[55.7,47.2] (top v=47.2 / Y=-47.2),
    #          l3=[55.7,23.7]->[32.79,23.7] (bot v=23.7 / Y=-23.7), l4=[55.7,47.2]->[55.7,23.7] (right X=55.7)
    #   Bay 2: l5=[32.79,-7.8]->[32.79,18.7] (left X=32.79), l6=[32.79,18.7]->[55.7,18.7] (top v=18.7 / Y=-18.7),
    #          l7=[55.7,-7.8]->[32.79,-7.8] (bot v=-7.8 / Y=+7.8), l8=[55.7,18.7]->[55.7,-7.8] (right X=55.7)
    cmds.append(SC.cmd("sketch.project", refs=[BAY1_CEIL_REF, BAY2_CEIL_REF], construction=True, projection_link=True))

    # Bay 1 Key rectangle (l9=bot, l10=right, l11=top, l12=left) — 4 explicit visible `print_clearance` dimensions!
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[33.04, 23.95], p1=[55.45, 46.95]))
    cmds.append(SC.cmd("sketch.dimension", entities=["l3", "l9"],  value="print_clearance"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l4", "l10"], value="print_clearance"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l2", "l11"], value="print_clearance"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "l12"], value="print_clearance"))

    # Bay 2 Key rectangle (l13=bot, l14=right, l15=top, l16=left) — 4 explicit visible `print_clearance` dimensions!
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[33.04, -7.55], p1=[55.45, 18.45]))
    cmds.append(SC.cmd("sketch.dimension", entities=["l7", "l13"], value="print_clearance"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l8", "l14"], value="print_clearance"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l6", "l15"], value="print_clearance"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l5", "l16"], value="print_clearance"))

    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="10.50 mm",
            direction="negative",  # -normal (+Z up into Stage_Y Bay 1 & Bay 2!)
            operation="join",
            targets=[body],
            name="Carrier_BayKeys_Ext",
        )
    )
    # Vertical R2.5 corner fillets on all 8 Bay 1 & Bay 2 key corners FIRST
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="2.5 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [33.04, -46.95, 138.0], [55.45, -46.95, 138.0], [55.45, -23.95, 138.0], [33.04, -23.95, 138.0],
                [33.04, -18.45, 138.0], [55.45, -18.45, 138.0], [55.45,   7.55, 138.0], [33.04,   7.55, 138.0],
            ],
            name="Carrier_BayKeys_VertR25",
        )
    )
    # Rolling R0.50 root fillets around BOTH Bay key bases at Z=132.80 + continuous 1.0 mm top lead-in chamfers!
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="0.50 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [44.245, -46.95, Z_STAGEPAD_TOP],
                [44.245, -18.45, Z_STAGEPAD_TOP],
            ],
            name="Carrier_BayKeys_RootR05",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.chamfer",
            body=body,
            distance="1.0 mm",
            tangent_chain=True,
            edges=[
                [44.245, -46.95, Z_STAGEPAD_TOP + 10.50],
                [44.245, -18.45, Z_STAGEPAD_TOP + 10.50],
            ],
            name="Carrier_BayKeys_LeadIn",
        )
    )
    f_keys.extend(["Carrier_BayKeys_Sk", "Carrier_BayKeys_Ext", "Carrier_BayKeys_VertR25",
                   "Carrier_BayKeys_RootR05", "Carrier_BayKeys_LeadIn"])
    cmds.append(SC.group_timeline("Associative Bay 1 & Bay 2 Keys", features=f_keys))

    # ------------------------------------------------------------------
    # Folder 3: Fastener Holes (ALL anchored to projected parent edges, 0 fixed pts!)
    # ------------------------------------------------------------------
    f_holes: List[str] = []
    _cut_clamp_4holes(cmds, "Clamp_M3_DirectTaps", 123.8, 2.8, "m3_tap_dia", "9.0 mm",
                      direction="positive", body=body, feats=f_holes)
    _cut_servoy_3holes(cmds, "ServoY_M3_DirectTaps", 124.0, 2.8, "m3_tap_dia", "7.0 mm",
                       direction="positive", body=body, feats=f_holes)
    _cut_wing_3holes(cmds, "Wing_M3_Clearance", 123.8, 3.4, "m3_hole_dia", "10.0 mm",
                     direction="positive", body=body, feats=f_holes,
                     ref_right=e_wp_right, ref_front=e_wp_front, ref_rear=e_wp_rear)
    _cut_wing_3holes(cmds, "Wing_M3_Cbore", 129.40, 6.2, "6.2 mm", "4.0 mm",
                     direction="positive", body=body, feats=f_holes,
                     ref_right=e_wp_right, ref_front=e_wp_front, ref_rear=e_wp_rear)
    cmds.append(SC.group_timeline("Direct-Tap & Portal Mount Holes", features=f_holes))

    # ------------------------------------------------------------------
    # Folder 4: Rolling Step Fillets & Continuous Tangent-Chain Exterior Chamfers
    # ------------------------------------------------------------------
    f_fin: List[str] = []
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="0.5 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [44.0, -55.5, Z_CLAMP_TOP],
                [77.5, -5.0, Z_CLAMP_TOP],
            ],
            name="Carrier_PadSteps_R05",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.chamfer",
            body=body,
            distance="0.45 mm",
            tangent_chain=True,
            edges=[
                [44.0, -67.2, Z_CARRIER_BOT],   # Full bottom flat-bed closed loop (45 deg -> 0% overhang!)
                [44.0, -55.5, Z_STAGEPAD_TOP],  # StagePad top front/right/rear loop
                [28.0, -23.0, Z_STAGEPAD_TOP],  # StagePad top left edge
                [85.5, -25.0, Z_WINGPAD_TOP],   # WingPad top closed loop
            ],
            name="Carrier_ExtChamfers_Chain",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="0.45 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [44.0, -67.2, Z_CLAMP_TOP],     # Front/right clamp step loop (rolls over R0.5 steps!)
                [45.0,  11.5, Z_CLAMP_TOP],     # Rear clamp step edge!
            ],
            name="Carrier_ClampStep_RoundR045",
        )
    )
    f_fin.extend(["Carrier_PadSteps_R05", "Carrier_ExtChamfers_Chain", "Carrier_ClampStep_RoundR045"])
    cmds.append(SC.assign_appearance(bodies=[body], color=COLOR_CARRIER))
    cmds.append(SC.group_timeline("Rolling Fillets & Continuous Chamfers", features=f_fin))
    cmds.append(SC.cmd("component.activate", component=0))
    return cmds


# ==============================================================================
# COMPONENT 2: `P2_XY_FrontRight_Saddle`
# ==============================================================================

def _build_saddle_commands() -> List[SC.Cmd]:
    body = "P2_XY_FrontRight_Saddle"
    cmds: List[SC.Cmd] = [
        SC.cmd("component.create", name=body, parent=0, grounded=False, activate=True),
    ]

    h_lwall = "base_stage_thickness - 1.0 mm"  # 16.00 mm nominal (149.5 -> 133.5) -> 18.00 mm @ thickness=19!

    # ------------------------------------------------------------------
    # Folder 1: Associative L-Wall & Dual Over-Stage Top Grab Lips (0 fixed pts, visible Stage_Y dims!)
    # ------------------------------------------------------------------
    f_body: List[str] = []

    # 1a. Front Wrap Wall (attached to live `Stage_Y_Table` top face `idx=41`, offset -0.50 -> Z=149.50!)
    _add_rect_anchored(
        cmds, "Saddle_FrontWall", STAGE_TOP_FACE,
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
        (28.0, -67.2), (74.5, -55.72),
        bot=("l1", "11.7 mm"), right=("l2", "13.5 mm"), top=("l1", "0.22 mm"), left=("l3", "4.79 mm"),
        offset="-0.50 mm", dist_expr=h_lwall, direction="negative",
        op="new", body=body, feats=f_body,
    )

    # 1b. Right Cheek Wrap Wall (bottom tracks `base_stage_thickness` -> live 2.20 mm pinch seam!)
    _add_rect_anchored(
        cmds, "Saddle_RightWall", STAGE_TOP_FACE,
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT],
        (61.2, -67.2), (74.5, 12.0),
        bot=("l1", "11.7 mm"), right=("l2", "13.5 mm"), top=("l1", "67.5 mm"), left=("l2", "0.2 mm"),
        offset="-0.50 mm", dist_expr=h_lwall, direction="negative",
        op="join", body=body, feats=f_body,
    )

    # 1c. Dual Positive Over-Stage Top Grab Lips (`Saddle_DualLips_Sk` — ZERO padlocks, visible projected-edge dimensions!)
    cmds.append(
        SC.cmd(
            "sketch.create",
            plane=STAGE_TOP_FACE,
            offset="-0.50 mm",
            activate_part=False,
            project_edges=False,
            name="Saddle_DualLips_Sk",
        )
    )
    # l1: Stage Front Y=-55.5, l2: Stage Right X=61.0 (LIVE!), l3: Bay1 Left X=32.79
    cmds.append(SC.cmd("sketch.project", refs=[EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
                       construction=True, projection_link=True))
    # Front Grab Lip (l4=bot -67.2, l5=right 74.5, l6=top -43.0, l7=left 28.0)
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[28.0, -67.2], p1=[74.5, -43.0]))
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "l4"], value="11.7 mm"))    # front wall outside stage
    cmds.append(SC.cmd("sketch.dimension", entities=["l2", "l5"], value="13.5 mm"))    # right wall outside stage (LIVE!)
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "l6"], value="12.5 mm"))    # front over-stage grab lip
    cmds.append(SC.cmd("sketch.dimension", entities=["l3", "l7"], value="4.79 mm"))    # left edge past Bay 1
    # Right-Rear Grab Lip (l8=bot -22.0, l9=right 74.5, l10=top 12.0, l11=left 53.0)
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[53.0, -22.0], p1=[74.5, 12.0]))
    cmds.append(SC.cmd("sketch.dimension", entities=["l6", "l8"], value="21.0 mm"))    # open Stage_X channel gap!
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l5", b="l9"))                 # flush right cheek (LIVE!)
    cmds.append(SC.cmd("sketch.dimension", entities=["l8", "l10"], value="34.0 mm"))   # rear grab lip length!
    cmds.append(SC.cmd("sketch.dimension", entities=["l2", "l11"], value="8.0 mm"))    # rear over-stage grab lip (LIVE!)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="5.50 mm",
            direction="positive",
            operation="join",
            targets=[body],
            name="Saddle_DualLips_Ext",
        )
    )
    f_body.extend(["Saddle_DualLips_Sk", "Saddle_DualLips_Ext"])

    # 1d. Clean Stage-Top Undercut Relief (`Z = [149.40, 150.20]`, +0.20 mm clear of Stage_Y Z=150.00!)
    _add_rect_anchored(
        cmds, "Saddle_StageTopClear", STAGE_TOP_FACE,
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
        (27.5, -55.72), (61.2, 12.5),
        bot=("l1", "0.22 mm"), right=("l2", "0.2 mm"), top=("l1", "68.0 mm"), left=("l3", "5.29 mm"),
        offset="-0.60 mm", dist_expr="0.80 mm", direction="positive",
        op="cut", body=body, feats=f_body,
    )

    # 1e. Matched `R3.0 mm` Outer Vertical Corners + inner R1.5 + native rolling R1.8 channel steps + R0.50 undercut!
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="3.0 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [28.0, -67.2, 144.0],
                [74.5, -67.2, 144.0],
                [74.5,  12.0, 144.0],
            ],
            name="Saddle_OuterVert_R3",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="1.5 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[[61.20, -55.72, 141.5]],
            name="Saddle_InnerCorner_R15",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="1.8 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [68.0, -43.0, 149.50],
                [68.0, -22.0, 149.50],
            ],
            name="Saddle_ChannelSteps_R18",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="0.50 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [44.0, -55.72, 150.20],
                [61.20, -5.0, 150.20],
            ],
            name="Saddle_UnderLipSeam_R05",
        )
    )
    f_body.extend(["Saddle_OuterVert_R3", "Saddle_InnerCorner_R15", "Saddle_ChannelSteps_R18", "Saddle_UnderLipSeam_R05"])

    # 1f. Onshape-`Lighten` Constant 4.5 mm Border CNC Side Pocket on Saddle's OWN live `+X` face!
    #     Sketch on +X face (normal=[1,0,0], local u=+Y, v=+Z): project bottom Z=133.5, channel top Z=149.5, front/rear channel verticals!
    saddle_x_face = {"face": [74.5, -28.0, 141.5]}
    e_sad_bot   = {"edge": [74.5, -28.0, Z_SADDLE_BOT], "body": body}    # l1: bottom Z=133.5 (LIVE with thickness!)
    e_sad_chan  = {"edge": [74.5, -32.5, Z_SADDLE_CHAN], "body": body}   # l2: channel floor Z=149.5
    e_sad_stepf = {"edge": [74.5, -43.0, 152.5], "body": body}           # l3: front lip step vertical Y=-43.0
    e_sad_stepr = {"edge": [74.5, -22.0, 152.5], "body": body}           # l4: rear lip step vertical Y=-22.0
    _cnc_pocket_anchored(
        cmds, "CNC_SaddleSide", saddle_x_face,
        [e_sad_bot, e_sad_chan, e_sad_stepf, e_sad_stepr],
        (-40.5, 138.0), (-14.5, 145.0),
        bot=("l1", "4.5 mm"), right=("l4", "7.5 mm"), top=("l2", "4.5 mm"), left=("l3", "2.5 mm"),
        corner_r=3.0, depth=2.4, body=body, feats=f_body,
        floor_pt=[72.1, -27.5, 138.0], rim_pt=[74.5, -27.5, 138.0], floor_r=1.0,
    )
    cmds.append(SC.group_timeline("Associative Saddle & Dual Over-Stage Lips", features=f_body))

    # ------------------------------------------------------------------
    # Folder 2: 4x Identical M3x30 Clearance & Flush Counterbores (0 fixed pts, visible Stage_Y dims!)
    # ------------------------------------------------------------------
    f_holes: List[str] = []
    _cut_clamp_4holes(cmds, "Saddle_M3_Clearance", 155.5, 3.4, "m3_hole_dia", "25.0 mm",
                      direction="negative", body=body, feats=f_holes)
    _cut_clamp_4holes(cmds, "Saddle_M3_Cbore_All4", 155.5, 6.2, "6.2 mm", "5.0 mm",
                      direction="negative", body=body, feats=f_holes)
    cmds.append(SC.group_timeline("4x M3x30 Clearance & Counterbores", features=f_holes))

    # ------------------------------------------------------------------
    # Folder 3: Continuous `tangent_chain=True` Exterior Chamfers
    # ------------------------------------------------------------------
    f_fin: List[str] = []
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="0.45 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[[57.0, -22.0, 150.20]],
            name="Saddle_InnerChanRoll_R045",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.chamfer",
            body=body,
            distance="0.45 mm",
            tangent_chain=True,
            edges=[
                [44.0, -67.2, Z_SADDLE_TOP],
                [51.0, -43.0, Z_SADDLE_TOP],
                [28.0, -55.0, Z_SADDLE_TOP],
                [63.0,  12.0, Z_SADDLE_TOP],
                [53.0,  -5.0, Z_SADDLE_TOP],
                [63.0, -22.0, Z_SADDLE_TOP],
                [44.0, -67.2, Z_SADDLE_BOT],
                [61.20, -21.0, Z_SADDLE_BOT],
                [74.5, -32.5, 149.50],
                [28.0, -43.0, 152.5],
                [53.0, -22.0, 152.5],
                [53.0,  12.0, 152.5],
                [61.20, 12.0, 141.5],
                [28.0, -55.72, 141.5],
            ],
            name="Saddle_ExtChamfers_Chain",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="0.45 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [44.0,  -43.0, 150.20],
                [61.20, -32.5, 149.50],
            ],
            name="Saddle_UnderLipRim_R045",
        )
    )
    f_fin.extend(["Saddle_InnerChanRoll_R045", "Saddle_ExtChamfers_Chain", "Saddle_UnderLipRim_R045"])
    cmds.append(SC.assign_appearance(bodies=[body], color=COLOR_SADDLE))
    cmds.append(SC.group_timeline("Continuous Exterior Chamfers", features=f_fin))
    cmds.append(SC.cmd("component.activate", component=0))
    return cmds


# ==============================================================================
# COMPONENT 3: `P2_XY_ServoY_Mount` (Bolt-On Open Servo-Y Bracket)
# ==============================================================================

def _build_servoy_mount_commands() -> List[SC.Cmd]:
    body = "P2_XY_ServoY_Mount"
    cmds: List[SC.Cmd] = [
        SC.cmd("component.create", name=body, parent=0, grounded=False, activate=True),
    ]

    # ------------------------------------------------------------------
    # Folder 1: Associative Open Servo-Y Shelf & L-Portal Riser (0 fixed pts, 0.0% overhang!)
    # ------------------------------------------------------------------
    f_body: List[str] = []

    # 1a. Flat Base Plate (`Z = [106.10, 109.70]`) attached directly to Carrier underside (`Z=124.20`, offset +18.10 -> 106.10)!
    #     On Carrier bottom (`n=[0,0,-1]`): local `u = +X`, `v = -Y` -> world Y in [-67.2, -26.2] is local v in [+26.2, +67.2]!
    _add_rect_anchored(
        cmds, "ServoY_FrontBase", {"face": [44.0, -55.0, Z_CARRIER_BOT]},
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
        (28.0, 26.2), (74.5, 67.2),
        bot=("l1", "29.3 mm"), right=("l2", "13.5 mm"), top=("l1", "11.7 mm"), left=("l3", "4.79 mm"),
        offset="18.10 mm", dist_expr="3.60 mm", direction="negative",
        op="new", body=body, feats=f_body,
    )

    # 1b. Open Servo-Y Shelf Extension (`X = [28.0, 63.0], Y = [-46.0, +4.2], Z = [106.10, 109.70]`)
    _add_rect_anchored(
        cmds, "ServoY_OpenShelf", "XY",
        [EDGE_STAGE_FRONT, EDGE_BAY1_LEFT],
        (28.0, -46.0), (63.0, 4.2),
        bot=("l1", "9.5 mm"), right=("l2", "30.21 mm"), top=("l1", "59.7 mm"), left=("l2", "4.79 mm"),
        offset=_fmt_expr(Z_SERVOY_BOT), dist_expr="3.60 mm",
        op="join", body=body, feats=f_body,
    )

    # 1c. Monolithic Front Flange + Right Portal Wall + Mid-Span Cross-Bridge (`Z = [109.70, 124.20]`)
    _add_rect_anchored(
        cmds, "ServoY_FrontFlange", "XY",
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
        (28.0, -67.2), (74.5, -45.5),
        bot=("l1", "11.7 mm"), right=("l2", "13.5 mm"), top=("l1", "10.0 mm"), left=("l3", "4.79 mm"),
        offset=_fmt_expr(Z_SERVOY_SHELF), dist_expr="14.50 mm",
        op="join", body=body, feats=f_body,
    )
    _add_rect_anchored(
        cmds, "ServoY_RightWall", "XY",
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT],
        (63.8, -46.0), (74.5, -26.2),
        bot=("l1", "9.5 mm"), right=("l2", "13.5 mm"), top=("l1", "29.3 mm"), left=("l2", "2.8 mm"),
        offset=_fmt_expr(Z_SERVOY_SHELF), dist_expr="14.50 mm",
        op="join", body=body, feats=f_body,
    )
    _add_rect_anchored(
        cmds, "ServoY_MidBridge", "XY",
        [EDGE_STAGE_FRONT, EDGE_STAGE_RIGHT, EDGE_BAY1_LEFT],
        (28.0, -34.8), (64.5, -26.2),
        bot=("l1", "20.7 mm"), right=("l2", "3.5 mm"), top=("l1", "29.3 mm"), left=("l3", "4.79 mm"),
        offset=_fmt_expr(Z_SERVOY_SHELF), dist_expr="14.50 mm",
        op="join", body=body, feats=f_body,
    )

    # 1d. Matched Vertical Corners (`R3.0 mm` at `(28.0, -67.2)` & `(74.5, -67.2)` matching Carrier & Saddle!)
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="3.0 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [28.0, -67.2, 115.0],
                [74.5, -67.2, 115.0],
                [74.5, -26.2, 115.0],
                [28.0,   4.2, 107.9],
                [63.0,   4.2, 107.9],
            ],
            name="ServoY_OuterVert_R3",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="2.5 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [63.8, -45.5, 117.0],
                [63.8, -34.8, 117.0],
                [63.0, -26.2, 107.9],
            ],
            name="ServoY_InnerVert_R25",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="1.5 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [28.0, -45.5, 117.0],
                [28.0, -34.8, 117.0],
                [28.0, -26.2, 117.0],
            ],
            name="ServoY_SlotVert_R15",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="1.5 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [45.0, -45.5, Z_SERVOY_SHELF],
                [45.0, -26.2, Z_SERVOY_SHELF],
            ],
            name="ServoY_FloorRoot_R15",
        )
    )
    f_body.extend(["ServoY_OuterVert_R3", "ServoY_InnerVert_R25", "ServoY_SlotVert_R15", "ServoY_FloorRoot_R15"])
    cmds.append(SC.group_timeline("Associative Open Servo-Y Shelf & Portal", features=f_body))

    # ------------------------------------------------------------------
    # Folder 2: Servo-Y Horn Bore, 4x M2.5 Bores & 3x M3x20 Counterbores (ALL projected-edge anchored!)
    # ------------------------------------------------------------------
    f_holes: List[str] = []
    _cut_xl430_mounts(cmds, "ServoY", FACE_SY_HORN, SY_X, SY_Y, 105.5, body=body, feats=f_holes)
    _cut_servoy_3holes(cmds, "ServoY_Mount_M3Clear", 105.5, 3.4, "m3_hole_dia", "19.5 mm",
                       direction="positive", body=body, feats=f_holes)
    _cut_servoy_3holes(cmds, "ServoY_Mount_M3Cbore", 105.5, 6.2, "6.2 mm", "5.30 mm",
                       direction="positive", body=body, feats=f_holes)
    cmds.append(SC.group_timeline("Servo-Y Mounts & 3x M3x20 Counterbores", features=f_holes))

    # ------------------------------------------------------------------
    # Folder 3: Continuous `tangent_chain=True` Exterior Chamfers & Rolling Shelf Edge Round
    # ------------------------------------------------------------------
    f_fin: List[str] = []
    cmds.append(
        SC.cmd(
            "solid.chamfer",
            body=body,
            distance="0.45 mm",
            tangent_chain=True,
            edges=[
                [44.0, -67.2, Z_SERVOY_BOT],
                [44.0, -67.2, Z_CARRIER_BOT],
            ],
            name="ServoY_ExtChamfers_Chain",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="0.45 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [45.0,    4.2, Z_SERVOY_SHELF],
                [28.0, -40.15, Z_SERVOY_SHELF],
            ],
            name="ServoY_ShelfTop_RoundR045",
        )
    )
    f_fin.extend(["ServoY_ExtChamfers_Chain", "ServoY_ShelfTop_RoundR045"])
    cmds.append(SC.assign_appearance(bodies=[body], color=COLOR_SERVOY))
    cmds.append(SC.group_timeline("Continuous Exterior Chamfers", features=f_fin))
    cmds.append(SC.cmd("component.activate", component=0))
    return cmds


# ==============================================================================
# COMPONENT 4: `P2_XY_ServoX_Wing` (Closed-Portal O-Frame w/ Matched R3.0 Corners!)
# ==============================================================================

def _build_servox_wing_commands() -> List[SC.Cmd]:
    body = "P2_XY_ServoX_Wing"
    cmds: List[SC.Cmd] = [
        SC.cmd("component.create", name=body, parent=0, grounded=False, activate=True),
    ]

    # Stable Carrier faces (never lost on Gate 6 chamfers!)
    carrier_x_face   = {"face": [93.5, 14.0, 128.5]}
    carrier_bot_ref  = {"face": [85.5, 14.0, Z_CARRIER_BOT], "body": "P2_XY_OpenDeck_Carrier"}  # projects Z=124.20 horiz!
    carrier_rear_ref = {"face": [78.0, 54.5, 128.5], "body": "P2_XY_OpenDeck_Carrier"}          # projects Y=54.50 vert!
    carrier_front_ref = {"face": [85.5, -25.0, 128.5], "body": "P2_XY_OpenDeck_Carrier"}        # projects Y=-25.00 vert!

    # ------------------------------------------------------------------
    # Folder 1: Associative Closed-Portal Open O-Frame (ALL sketches projected-edge anchored, ZERO origin dims!)
    # ------------------------------------------------------------------
    f_portal: List[str] = []

    # 1a. Rear L-Portal + Lower Wing + Underside Ribs (attached directly to Carrier outer `+X=93.50` face!)
    #     On `+X=93.50` face (normal=+X, local u=+Y, v=+Z):
    #     Project Carrier bottom (`l1`: Z=124.20), rear (`l2`: Y=54.50), front (`l3`: Y=-25.00)!
    rear_l_pts = [
        [-25.0, 66.5], [-13.5, 66.5], [-13.5, 71.8], [-3.0, 71.8],
        [-3.0, 66.5],  [5.5, 66.5],   [5.5, 71.8],   [45.5, 71.8],
        [45.5, 66.5],  [54.5, 66.5],  [54.5, 124.2], [41.0, 124.2],
        [41.0, 75.4],  [-25.0, 75.4],
    ]
    cmds.append(
        SC.cmd(
            "sketch.create",
            plane=carrier_x_face,
            activate_part=False,
            project_edges=False,
            name="Wing_RearLPortal_Sk",
        )
    )
    cmds.append(SC.cmd("sketch.project", refs=[carrier_bot_ref, carrier_rear_ref, carrier_front_ref],
                       construction=True, projection_link=True))
    # l4..l17 are the 14 sides of the closed L-portal polygon (p7..p20 are the 14 vertices):
    #   l4:  [-25,66.5]->[-13.5,66.5] (H)   l5:  [-13.5,66.5]->[-13.5,71.8] (V)
    #   l6:  [-13.5,71.8]->[-3,71.8]  (H)   l7:  [-3,71.8]->[-3,66.5]       (V)
    #   l8:  [-3,66.5]->[5.5,66.5]    (H)   l9:  [5.5,66.5]->[5.5,71.8]     (V)
    #   l10: [5.5,71.8]->[45.5,71.8]  (H)   l11: [45.5,71.8]->[45.5,66.5]   (V)
    #   l12: [45.5,66.5]->[54.5,66.5] (H)   l13: [54.5,66.5]->[54.5,124.2]  (V, rear!)
    #   l14: [54.5,124.2]->[41,124.2] (H, top!) l15: [41,124.2]->[41,75.4]  (V, inner spine)
    #   l16: [41,75.4]->[-25,75.4]    (H, mount!) l17: [-25,75.4]->[-25,66.5] (V, front!)
    cmds.append(SC.cmd("sketch.line", points=rear_l_pts, closed=True))
    for i in range(4, 18):
        cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", line=f"l{i}", mode="horizontal" if i % 2 == 0 else "vertical"))
    # Anchor outer silhouette collinear with Carrier's projected bottom (`l1`), rear (`l2`), and front (`l3`)!
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l1", b="l14"))   # top Z=124.20 flush with Carrier underside!
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l2", b="l13"))   # rear Y=54.50 flush with Carrier rear!
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l3", b="l17"))   # front Y=-25.00 flush with Carrier front!
    # Clean engineering dimensions (Z heights & Y bay widths — ZERO origin dimensions!)
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "l16"],  value="48.8 mm"))  # top Z=124.2 -> mount face Z=75.4
    cmds.append(SC.cmd("sketch.dimension", entities=["l16", "l6"],  value="3.6 mm"))   # lower wing plate thickness (75.4 -> 71.8)
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l6", b="l10"))                # coplanar Z=71.8 relief ceiling
    cmds.append(SC.cmd("sketch.dimension", entities=["l6", "l4"],   value="5.3 mm"))   # underside foot height (71.8 -> 66.5)
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l4", b="l8"))                 # coplanar Z=66.5 feet bottom
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l4", b="l12"))                # coplanar Z=66.5 rear skirt bottom
    cmds.append(SC.cmd("sketch.dimension", entities=["l14"],        value="13.5 mm"))  # rear spine wall thickness
    cmds.append(SC.cmd("sketch.dimension", entities=["l4"],         value="11.5 mm"))  # FrontFoot length
    cmds.append(SC.cmd("sketch.dimension", entities=["l6"],         value="10.5 mm"))  # Front M2.5 bolt-head cutout
    cmds.append(SC.cmd("sketch.dimension", entities=["l8"],         value="8.5 mm"))   # MidRib length
    cmds.append(SC.cmd("sketch.dimension", entities=["l10"],        value="40.0 mm"))  # PinionX clearance bay!
    # Sketch fillets: inner spine root R2.2 (`l15.end`), FrontFoot inner corner R1.5 (`l4.end`), 7x rib transitions R1.4!
    cmds.append(SC.cmd("sketch.fillet", point="l15.end", radius="2.2 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l4.end",  radius="1.5 mm"))
    cmds.append(SC.cmd("sketch.fillet", points=["l5.end", "l6.end", "l7.end", "l8.end", "l9.end", "l10.end", "l11.end"], radius="1.4 mm"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="30.5000 mm",
            direction="negative",
            operation="new",
            body_name=body,
            name="Wing_RearLPortal_Ext",
        )
    )
    f_portal.extend(["Wing_RearLPortal_Sk", "Wing_RearLPortal_Ext"])

    # 1b. Front Portal Column (`X = [77.5, 93.5]`, 16.0 mm wide x `Y = [-25.0, -13.5]`, `Z = [74.5, 124.20]`)
    #     Anchored to Wing's own `+X=93.5` face edges (top Z=124.2, front Y=-25.0, lower-wing mount Z=75.4)!
    wing_x_face = {"face": [93.5, 48.0, 98.0]}
    e_w_top   = {"edge": [93.5, 48.0, Z_CARRIER_BOT], "body": body}  # l1: Z=124.20
    e_w_front = {"edge": [93.5, -25.0, 71.0], "body": body}          # l2: Y=-25.00
    e_w_mount = {"edge": [93.5, 10.0, 75.4], "body": body}           # l3: Z=75.40
    _add_rect_anchored(
        cmds, "Wing_FrontPortalCol", wing_x_face,
        [e_w_top, e_w_front, e_w_mount],
        (-25.0, 74.5), (-13.5, Z_CARRIER_BOT),
        bot=("l3", "0.9 mm"), right=("l2", "11.5 mm"), top=("l1", 0), left=("l2", 0),
        dist_expr="16.0000 mm", direction="negative",
        op="join", body=body, feats=f_portal,
    )

    # 1c. Top-Right Portal Tie Beam (`X = [89.0, 93.5]`, `Z = [115.0, 124.20]` = 9.2 mm tall -> +5.50 mm XL430 lift clear!)
    #     Anchored to Wing's own top (`Z=124.2`), FrontCol inner (`Y=-13.5`), and RearSpine inner (`Y=41.0`)!
    e_w_fcol_in = {"edge": [93.5, -13.5, 98.0], "body": body}        # l2: Y=-13.50
    e_w_spin_in = {"edge": [93.5, 41.0, 98.0], "body": body}         # l3: Y=41.00
    tie_pts = [
        [-15.5, 113.0], [-13.5, 113.0], [-13.5, 115.0], [41.0, 115.0],
        [41.0, 113.0],  [43.0, 113.0],  [43.0, Z_CARRIER_BOT], [-15.5, Z_CARRIER_BOT],
    ]
    cmds.append(
        SC.cmd(
            "sketch.create",
            plane=wing_x_face,
            activate_part=False,
            project_edges=False,
            name="Wing_TopRightTie_Sk",
        )
    )
    cmds.append(SC.cmd("sketch.project", refs=[e_w_top, e_w_fcol_in, e_w_spin_in], construction=True, projection_link=True))
    # l4..l11:
    #   l4: [-15.5,113]->[-13.5,113] (H)  l5: [-13.5,113]->[-13.5,115] (V, collinear w/ l2!)
    #   l6: [-13.5,115]->[41,115]    (H)  l7: [41,115]->[41,113]       (V, collinear w/ l3!)
    #   l8: [41,113]->[43,113]       (H)  l9: [43,113]->[43,124.2]     (V)
    #   l10:[43,124.2]->[-15.5,124.2](H, collinear w/ l1!) l11: [-15.5,124.2]->[-15.5,113] (V)
    cmds.append(SC.cmd("sketch.line", points=tie_pts, closed=True))
    for i in range(4, 12):
        cmds.append(SC.cmd("sketch.constraint.horizontal_vertical", line=f"l{i}", mode="horizontal" if i % 2 == 0 else "vertical"))
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l1", b="l10"))   # top flush Z=124.20!
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l2", b="l5"))    # flush w/ FrontCol inner Y=-13.5!
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l3", b="l7"))    # flush w/ RearSpine inner Y=41.0!
    cmds.append(SC.cmd("sketch.dimension", entities=["l1", "l6"], value="9.2 mm"))  # tie beam height (124.2 -> 115.0)
    cmds.append(SC.cmd("sketch.dimension", entities=["l6", "l4"], value="2.0 mm"))  # fillet apron step
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l4", b="l8"))              # coplanar aprons
    cmds.append(SC.cmd("sketch.dimension", entities=["l4"], value="2.0 mm"))        # left overlap into FrontCol
    cmds.append(SC.cmd("sketch.dimension", entities=["l8"], value="2.0 mm"))        # right overlap into RearSpine
    cmds.append(SC.cmd("sketch.fillet", points=["l5.end", "l6.end"], radius="1.8 mm"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="4.5000 mm",
            direction="negative",
            operation="join",
            targets=[body],
            name="Wing_TopRightTie_Ext",
        )
    )
    f_portal.extend(["Wing_TopRightTie_Sk", "Wing_TopRightTie_Ext"])

    # 1d. MATCHED `R3.0 mm` VERTICAL OUTER CORNERS FLUSH WITH `Carrier` + smooth R2.0 inner corners!
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="3.0 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [93.5, -25.0, 98.0],
                [93.5,  54.5, 98.0],
                [63.0,  54.5, 98.0],
            ],
            name="Wing_OuterVert_R3_Matched",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="2.0 mm",
            corner="rolling",
            tangent_chain=False,
            edges=[
                [77.5, -13.5, 98.0],
                [77.5, -25.0, 98.0],
                [63.0, -25.0, 71.0],
                [63.0,  41.0, 98.0],
            ],
            name="Wing_InnerVert_R2",
        )
    )
    f_portal.extend(["Wing_OuterVert_R3_Matched", "Wing_InnerVert_R2"])

    # 1e. Onshape-`Lighten` Dual-Bay CNC Pocket on Rear Spine `+Y = 54.5` (anchored to Wing's OWN rear face edges!)
    #     Sketch on Wing `+Y=54.5` face (normal=[0,1,0], local u=-X, v=+Z):
    #     Project Wing left X=63.0 (u=-63.0), right X=93.5 (u=-93.5), bot Z=66.5 (v=66.5), top Z=124.2 (v=124.2)!
    wing_rear_face = {"face": [78.0, 54.5, 95.0]}
    e_wr_bot   = {"edge": [78.0, 54.5, 66.5], "body": body}            # l1: Z=66.5
    e_wr_top   = {"edge": [78.0, 54.5, Z_CARRIER_BOT], "body": body}   # l2: Z=124.2
    e_wr_left  = {"face": [63.0, 48.0, 95.0], "body": body}            # l3: X=63.0 -> u=-63.0 (right side in local u=-X!)
    e_wr_right = {"face": [93.5, 48.0, 95.0], "body": body}            # l4: X=93.5 -> u=-93.5 (left side in local u=-X!)

    _cnc_pocket_anchored(
        cmds, "CNC_WingRearL", wing_rear_face,
        [e_wr_bot, e_wr_top, e_wr_left, e_wr_right],
        (-76.25, 78.0), (-67.5, 107.5),
        bot=("l1", "11.5 mm"), right=("l3", "4.5 mm"), top=("l2", "16.7 mm"), left=("l3", "13.25 mm"),
        corner_r=3.0, depth=2.6, body=body, feats=f_portal,
        floor_pt=[71.875, 51.9, 78.0], rim_pt=[71.875, 54.5, 78.0],
    )
    _cnc_pocket_anchored(
        cmds, "CNC_WingRearR", wing_rear_face,
        [e_wr_bot, e_wr_top, e_wr_left, e_wr_right],
        (-89.0, 78.0), (-80.25, 107.5),
        bot=("l1", "11.5 mm"), right=("l4", "13.25 mm"), top=("l2", "16.7 mm"), left=("l4", "4.5 mm"),
        corner_r=3.0, depth=2.6, body=body, feats=f_portal,
        floor_pt=[84.625, 51.9, 78.0], rim_pt=[84.625, 54.5, 78.0],
    )
    cmds.append(SC.group_timeline("Associative Closed-Portal Wing & CNC Bays", features=f_portal))

    # ------------------------------------------------------------------
    # Folder 2: Servo-X Horn Bore, 4x M2.5 Bores & 3x M3 Direct-Tap Holes (ALL projected-edge anchored!)
    # ------------------------------------------------------------------
    f_holes: List[str] = []
    _cut_xl430_mounts(cmds, "ServoX", FACE_SX_HORN, SX_X, SX_Y, 71.2, body=body, feats=f_holes)
    _cut_wing_3holes(
        cmds, "Wing_M3_DirectTaps", Z_CARRIER_BOT + 0.2, 2.8, "m3_tap_dia", "12.2 mm",
        direction="negative", body=body, feats=f_holes,
        ref_right={"face": [93.5, 48.0, 95.0], "body": body},
        ref_front={"face": [85.5, -25.0, 95.0], "body": body},
        ref_rear={"face": [78.0, 54.5, 95.0], "body": body},
    )
    cmds.append(SC.group_timeline("Servo-X Mounts & Direct-Tap M3", features=f_holes))

    # ------------------------------------------------------------------
    # Folder 3: Rolling Interior Fillets & Continuous `tangent_chain=True` Exterior Chamfers
    # ------------------------------------------------------------------
    f_fin: List[str] = []
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="2.2 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[[84.5, -13.5, 75.4]],
            name="Wing_FrontCol_RootR22",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="1.0 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [89.0, -13.5, 119.5],
                [89.0,  41.0, 119.5],
            ],
            name="Wing_TieBeam_RootsR1",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.chamfer",
            body=body,
            distance="0.45 mm",
            tangent_chain=True,
            edges=[
                [85.5, -25.0, Z_CARRIER_BOT],
                [93.5,  14.0, 115.0],
                [63.0,  14.0,  71.8],
                [78.0, -25.0,  66.5],
            ],
            name="Wing_ExtChamfers_Chain",
        )
    )
    cmds.append(
        SC.cmd(
            "solid.fillet",
            body=body,
            radius="0.45 mm",
            corner="rolling",
            tangent_chain=True,
            edges=[
                [89.0,  14.0, 115.0],
                [63.0,  14.0,  75.4],
            ],
            name="Wing_ExtRounds_R045",
        )
    )
    f_fin.extend(["Wing_FrontCol_RootR22", "Wing_TieBeam_RootsR1", "Wing_ExtChamfers_Chain", "Wing_ExtRounds_R045"])
    cmds.append(SC.assign_appearance(bodies=[body], color=COLOR_WING))
    cmds.append(SC.group_timeline("Rolling Fillets & Continuous Chamfers", features=f_fin))
    cmds.append(SC.cmd("component.activate", component=0))
    return cmds


# ==============================================================================
# PUBLIC MODULE API FOR `scripts/sc_build_master.py`
# ==============================================================================

def build_xy_mod_commands() -> List[SC.Cmd]:
    """Return full associative SolidCraft command list creating all 4 Pass 3 XY components under `parent=0`."""
    cmds: List[SC.Cmd] = []
    cmds.extend(_build_carrier_commands())
    cmds.extend(_build_saddle_commands())
    cmds.extend(_build_servoy_mount_commands())
    cmds.extend(_build_servox_wing_commands())
    cmds.append(SC.cmd("component.activate", component=0))
    return cmds


def audit_xy_sketch_hygiene(sc_path: Path, xy_comps: Sequence[str]) -> Dict[str, Any]:
    """Audit EVERY sketch of the 4 XY components in `document.json` for zero fixed pts, zero origin dims, and visible dims."""
    with zipfile.ZipFile(sc_path) as zf:
        doc = json.loads(zf.read("document.json"))
    comp_by_id = {c["id"]: c["name"] for c in doc.get("components", [])}
    target_set = set(xy_comps)

    sketches_report: List[Dict[str, Any]] = []
    total_fixed_bad = 0
    total_origin_dims = 0
    total_dims = 0
    total_proj = 0

    for f in doc.get("features", []):
        cname = comp_by_id.get(f.get("component"), "")
        if cname not in target_set or f.get("type") != "sketch":
            continue
        sk = f.get("sketch", {})
        if not isinstance(sk, dict):
            continue
        pts = sk.get("points", [])
        cons = sk.get("constraints", [])
        links = sk.get("links", [])

        # Identify origin index (usually 0)
        origin_idx = next((i for i, p in enumerate(pts) if p.get("id") == "origin"), 0)
        fixed_bad = [p for p in pts if p.get("fixed") and p.get("id") != "origin" and not p.get("link")]
        dims = [
            c for c in cons
            if isinstance(c, dict) and ("value" in c or "expr" in c or c.get("type") in (
                "distance", "length", "radius", "diameter", "angle", "distance_x", "distance_y", "offset_distance"
            ))
        ]
        origin_dims = [
            d for d in dims
            if d.get("p") == origin_idx or d.get("q") == origin_idx
        ]
        total_fixed_bad += len(fixed_bad)
        total_origin_dims += len(origin_dims)
        total_dims += len(dims)
        total_proj += len(links)
        sketches_report.append({
            "component": cname,
            "sketch": f.get("name", "?"),
            "fixed_bad": len(fixed_bad),
            "origin_dims": len(origin_dims),
            "dims": len(dims),
            "proj_links": len(links),
        })

    return {
        "total_sketches": len(sketches_report),
        "total_fixed_bad": total_fixed_bad,
        "total_origin_dims": total_origin_dims,
        "total_visible_dims": total_dims,
        "total_proj_links": total_proj,
        "passed": (total_fixed_bad == 0 and total_origin_dims == 0),
        "sketches": sketches_report,
    }


def build_xy_metadata(
    body_info: Dict[str, Dict[str, Any]],
    *,
    dfm_summary: Optional[Dict[str, Any]] = None,
    slew_audit: Optional[Dict[str, int]] = None,
    gate6_smoke: Optional[Dict[str, Any]] = None,
    sketch_hygiene: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build exact `scans/analysis/p3_xy_meta.json` manifest consumed by `sc_build_master.py`, Tool 1 FEA & Tool 2 Planner."""
    fasteners: List[Dict[str, Any]] = []
    fea_bolts: List[Dict[str, Any]] = []

    for b in CLAMP_BOLTS_XY:
        fasteners.append({
            "name": b["name"],
            "origin_xyz": [b["x"], b["y"], b["z_top"]],
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 127.7],
            "axis_dir": [0.0, 0.0, 1.0],
            "head_dia": 5.5,
            "shaft_dia": 3.0,
            "shaft_len": b["shaft_len"],
            "start_offset_mm": 0.5,
            "driver_reach_mm": 40.0,
            "stage": "on_microscope",
            "pins_parts": ["P2_XY_FrontRight_Saddle", "P2_XY_OpenDeck_Carrier"],
            "ignore_bodies": ["P2_XY_FrontRight_Saddle", "P2_XY_OpenDeck_Carrier"],
        })
        fea_bolts.append({
            "name": b["name"],
            "head_body": "P2_XY_FrontRight_Saddle",
            "tap_body": "P2_XY_OpenDeck_Carrier",
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 127.7],
            "axis_dir": [0.0, 0.0, 1.0],
            "preload_N": 150.0,
        })

    for b in SERVOY_BOLTS_XY:
        fasteners.append({
            "name": b["name"],
            "origin_xyz": [b["x"], b["y"], b["z_bot"]],
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 127.7],
            "axis_dir": [0.0, 0.0, -1.0],
            "head_dia": 5.5,
            "shaft_dia": 3.0,
            "shaft_len": b["shaft_len"],
            "start_offset_mm": 0.5,
            "driver_reach_mm": 40.0,
            "stage": "on_microscope",
            "pins_parts": ["P2_XY_ServoY_Mount", "P2_XY_OpenDeck_Carrier"],
            "ignore_bodies": ["P2_XY_ServoY_Mount", "P2_XY_OpenDeck_Carrier"],
        })
        fea_bolts.append({
            "name": b["name"],
            "head_body": "P2_XY_ServoY_Mount",
            "tap_body": "P2_XY_OpenDeck_Carrier",
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 127.7],
            "axis_dir": [0.0, 0.0, -1.0],
            "preload_N": 150.0,
        })

    for b in WING_BOLTS_XY:
        fasteners.append({
            "name": b["name"],
            "origin_xyz": [b["x"], b["y"], b["z_top"]],
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 118.2],
            "axis_dir": [0.0, 0.0, 1.0],
            "head_dia": 5.5,
            "shaft_dia": 3.0,
            "shaft_len": b["shaft_len"],
            "start_offset_mm": 0.5,
            "driver_reach_mm": 40.0,
            "stage": "on_microscope",
            "pins_parts": ["P2_XY_OpenDeck_Carrier", "P2_XY_ServoX_Wing"],
            "ignore_bodies": ["P2_XY_OpenDeck_Carrier", "P2_XY_ServoX_Wing"],
        })
        fea_bolts.append({
            "name": b["name"],
            "head_body": "P2_XY_OpenDeck_Carrier",
            "tap_body": "P2_XY_ServoX_Wing",
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 118.2],
            "axis_dir": [0.0, 0.0, 1.0],
            "preload_N": 150.0,
        })

    for idx, (bx, by) in enumerate(SERVO_Y_M25_XY, 1):
        fasteners.append({
            "name": f"ServoY_M25_{idx}",
            "origin_xyz": [bx, by, Z_SERVOY_SHELF],
            "head_xyz": [bx, by, Z_SERVOY_SHELF],
            "tap_xyz": [bx, by, 102.0],
            "axis_dir": [0.0, 0.0, 1.0],
            "head_dia": 4.5,
            "shaft_dia": 2.5,
            "shaft_len": 10.0,
            "start_offset_mm": 0.4,
            "driver_reach_mm": 40.0,
            "stage": "bench_subassembly",
            "pins_parts": ["P2_XY_ServoY_Mount", "XL430_W250_T"],
            "ignore_bodies": ["XL430_W250_T"],
        })

    for idx, (bx, by) in enumerate(SERVO_X_M25_XY, 1):
        fasteners.append({
            "name": f"ServoX_M25_{idx}",
            "origin_xyz": [bx, by, 71.8],
            "head_xyz": [bx, by, 71.8],
            "tap_xyz": [bx, by, 79.5],
            "axis_dir": [0.0, 0.0, -1.0],
            "head_dia": 4.5,
            "shaft_dia": 2.5,
            "shaft_len": 10.0,
            "start_offset_mm": 0.4,
            "driver_reach_mm": 40.0,
            "stage": "bench_subassembly",
            "pins_parts": ["P2_XY_ServoX_Wing", "XL430_W250_T (2)"],
            "ignore_bodies": ["XL430_W250_T (2)"],
        })

    parts_meta = {nm: {"bbox": info["bbox"], "closed": info["closed"]} for nm, info in body_info.items()}
    return {
        "author": "stage-builder",
        "concept": "Pass 3 Associative 4-Part XY System (Zero-Fix Projected-Edge Sketches + Bay 1/2 Keys + Bolt-On ServoY + Portal ServoX)",
        "parts": parts_meta,
        "bench_subassemblies": {
            "SubAsm_XY_ServoY": {
                "parts": ["P2_XY_ServoY_Mount", "XL430_W250_T", "P2_XY_UpperY_Pinion"],
                "install_dir": [0.0, 1.0, 0.0],
            },
            "SubAsm_XY_ServoX": {
                "parts": ["P2_XY_ServoX_Wing", "XL430_W250_T (2)", "P2_XY_LowerX_Pinion"],
                "install_dir": [-1.0, 0.0, 0.0],
            },
        },
        "servos": {"XL430_XY_Y": MAT_SERVO_Y, "XL430_XY_X": MAT_SERVO_X},
        "envelope_mm": {
            "X_max": round(max(float(v["bbox"]["max"][0]) for v in body_info.values()), 2),
            "Y_min": round(min(float(v["bbox"]["min"][1]) for v in body_info.values()), 2),
            "Y_max": round(max(float(v["bbox"]["max"][1]) for v in body_info.values()), 2),
            "Z_min": round(min(float(v["bbox"]["min"][2]) for v in body_info.values()), 2),
            "Z_carrier_bot": Z_CARRIER_BOT,
            "clamp_seam_mm": round(Z_SADDLE_BOT - Z_CLAMP_TOP, 2),
            "bay_keys_z_range": [132.80, 143.30],
            "matched_outer_corner_r_mm": 3.0,
        },
        "fasteners": fasteners,
        "fea_bolts": fea_bolts,
        "fea_servos": [
            {
                "name": "Servo_Y",
                "body": "P2_XY_ServoY_Mount",
                "horn_xyz": [SY_X, SY_Y, 113.2],
                "knob_xyz": [KX, KY, 113.2],
                "shaft_axis": [0.0, 0.0, 1.0],
                "r_pitch_mm": 16.0,
                "pressure_angle_deg": 20.0,
                "mount_holes_xyz": [[x, y, 108.0] for x, y in SERVO_Y_M25_XY],
                "patch_radius_mm": 4.0,
            },
            {
                "name": "Servo_X",
                "body": "P2_XY_ServoX_Wing",
                "horn_xyz": [SX_X, SX_Y, 68.3],
                "knob_xyz": [KX, KY, 68.3],
                "shaft_axis": [0.0, 0.0, -1.0],
                "r_pitch_mm": 16.0,
                "pressure_angle_deg": 20.0,
                "mount_holes_xyz": [[x, y, 73.6] for x, y in SERVO_X_M25_XY],
                "patch_radius_mm": 4.0,
            },
        ],
        "slew_audit": slew_audit or {},
        "dfm_summary": dfm_summary or {},
        "gate6_smoke": gate6_smoke or {},
        "sketch_hygiene": sketch_hygiene or {},
    }


# ==============================================================================
# SELF-VERIFICATION HARNESS (Sketch Hygiene + DOF + Static + DFM + Gate 6)
# ==============================================================================

def _resolve_skeleton(tmp_dir: Path) -> Path:
    for cand in (
        ANALYSIS_DIR / "_master_base_skeleton.sc",
        SC.CAD_DIR / "archive" / "scratch_backups" / "_master_base_skeleton.sc",
    ):
        if cand.exists():
            return cand
    # Fallback: build fresh base skeleton inside tmp_dir (never touches top-level cad/)!
    from scripts import sc_build_master
    out = tmp_dir / "_master_base_skeleton.sc"
    SC.run_script(sc_build_master.build_base_skeleton_commands(), save_file=out, param_check="strict", timeout=240)
    return out


def _mod_overlaps(res: Dict[str, Any], mod_names: Sequence[str]) -> List[Dict[str, Any]]:
    assert "interferences" in res, f"Unexpected inspect.interference payload: {list(res.keys())}"
    mset = set(mod_names)
    return [
        p for p in res["interferences"]
        if (p.get("a") in mset or p.get("b") in mset) and float(p.get("volume_mm3", 0.0)) > 0.05
    ]


def main() -> None:
    t0 = time.time()
    xy_names = [
        "P2_XY_OpenDeck_Carrier",
        "P2_XY_FrontRight_Saddle",
        "P2_XY_ServoY_Mount",
        "P2_XY_ServoX_Wing",
    ]
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    DFM_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        skel_sc = _resolve_skeleton(td_path)
        test_sc = td_path / "p3_xy_hygiene_test.sc"
        print(f"=== 1. Building All 4 Associative XY Components on `{skel_sc.name}` ===", flush=True)

        cmds = build_xy_mod_commands()
        # Audit DOF of EVERY XY sketch inline via `sketch.inspect` before `sketch.finish`!
        # (Also verify pure build with exact exported `build_xy_mod_commands()`!)
        xy_gears_sc = SC.PARTS_DIR / "02_xy_herringbone_gears.sc"
        test_cmds = list(cmds)
        if xy_gears_sc.exists():
            test_cmds.append(SC.insert_design(xy_gears_sc, name="Ref_XY_Herringbone_Gears"))
        test_cmds.extend([
            SC.cmd("inspect.measure", bodies=xy_names),
            SC.cmd("inspect.interference"),
        ])
        res = SC.run_script(test_cmds, in_file=skel_sc, save_file=test_sc, results=True, param_check="strict", timeout=240)
        meas_res, intf_res = res[-2], res[-1]
        body_info = {b["name"]: b for b in meas_res["bodies"]}
        for nm in xy_names:
            assert nm in body_info and body_info[nm]["closed"], f"{nm} missing or not closed!"
            mn, mx = body_info[nm]["bbox"]["min"], body_info[nm]["bbox"]["max"]
            print(f"  {nm:26s} closed=True | X=[{mn[0]:6.2f},{mx[0]:6.2f}] Y=[{mn[1]:6.2f},{mx[1]:6.2f}] Z=[{mn[2]:6.2f},{mx[2]:6.2f}]", flush=True)

        ev = SC.eval_design(test_sc)
        tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
        assert not tl_errs, f"Timeline errors: {tl_errs}"
        nom_hits = _mod_overlaps(intf_res, xy_names)
        print(f"  Static B-Rep Interference: {len(nom_hits)} overlaps"
              + (f" -> {[(h['a'], h['b'], round(h['volume_mm3'], 3)) for h in nom_hits]}" if nom_hits else " (CLEAN!)"), flush=True)

        # 2. Strict Sketch Hygiene Audit (`document.json` + live `sketch.inspect` DOF check on ALL 37 sketches!)
        print("\n=== 2. Auditing Sketch Hygiene (0 Fixed Points, 0 Origin Dims, DOF==0 across ALL XY Sketches) ===", flush=True)
        hyg = audit_xy_sketch_hygiene(test_sc, xy_names)
        # Also run `sketch.inspect` on EVERY XY sketch in one script call to verify `dof == 0`!
        dof_cmds: List[SC.Cmd] = []
        sk_list = [(s["component"], s["sketch"]) for s in hyg["sketches"]]
        for comp_nm, sk_nm in sk_list:
            dof_cmds.append(SC.cmd("component.activate", component=comp_nm))
            dof_cmds.append(SC.cmd("sketch.inspect", sketch=sk_nm))
        dof_res = SC.run_script(dof_cmds, in_file=test_sc, results=True, param_check="strict", timeout=120)
        dof_nonzero: List[Tuple[str, str, int]] = []
        for idx, (comp_nm, sk_nm) in enumerate(sk_list):
            ins = dof_res[2 * idx + 1]
            dof_val = int(ins.get("dof", -1))
            hyg["sketches"][idx]["dof"] = dof_val
            if dof_val != 0:
                dof_nonzero.append((comp_nm, sk_nm, dof_val))
            s = hyg["sketches"][idx]
            flag = ""
            if s["fixed_bad"] or s["origin_dims"] or dof_val != 0:
                flag = "  <-- ISSUE!"
            print(f"  {comp_nm:25s} | {sk_nm:26s} | fixed={s['fixed_bad']} | orig_dim={s['origin_dims']} | dof={dof_val:2d} | dims={s['dims']:2d} | proj={s['proj_links']}{flag}", flush=True)
        hyg["dof_nonzero_count"] = len(dof_nonzero)
        hyg["passed"] = hyg["passed"] and (len(dof_nonzero) == 0)
        print(f"  SKETCH HYGIENE VERDICT: {'PASS' if hyg['passed'] else 'FAIL'} | "
              f"sketches={hyg['total_sketches']} fixed_bad={hyg['total_fixed_bad']} "
              f"origin_dims={hyg['total_origin_dims']} dof_nonzero={len(dof_nonzero)} "
              f"visible_dims={hyg['total_visible_dims']} proj_links={hyg['total_proj_links']}", flush=True)

        # 3. Upgraded 5-Check `scripts/sc_dfm_lint.py` Audit (ALL 4 XY Bodies Together!)
        print("\n=== 3. Running UPGRADED 5-Check `scripts/sc_dfm_lint.py` ===", flush=True)
        dfm_json = DFM_DIR / "p3_xy_all4_dfm.json"
        dfm_png = DFM_DIR / "p3_xy_all4_dfm.png"
        proc = subprocess.run(
            [
                sys.executable, "-m", "scripts.sc_dfm_lint", str(test_sc),
                "--bodies", ",".join(xy_names),
                "--out-json", str(dfm_json),
                "--out-png", str(dfm_png),
                "--out-dir", str(DFM_DIR / "parts"),
                "--no-fail-exit",
            ],
            capture_output=True, text=True, timeout=240,
        )
        print(proc.stdout.strip(), flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"sc_dfm_lint failed:\n{proc.stderr}")
        dfm_rep = json.loads(dfm_json.read_text(encoding="utf-8"))

        # 4. Gate 6 Live Base-Edit Propagation (`base_stage_width=124 mm` & `base_stage_thickness=19 mm`!)
        print("\n=== 4. Running Gate 6 Live Base-Edit Propagation (`width 122->124`, `thickness 17->19`) ===", flush=True)
        g6_sc = td_path / "p3_xy_gate6.sc"
        g6_script = td_path / "g6.json"
        g6_script.write_text(json.dumps({"commands": [
            SC.cmd("inspect.measure", bodies=["Stage_Y_Table"] + xy_names),
            SC.cmd("inspect.interference"),
        ]}), encoding="utf-8")
        g6_json_out = td_path / "g6_out.json"
        proc_g6 = subprocess.run(
            [
                SC.SC_EXE, "run", str(g6_script),
                "--in", str(test_sc),
                "--param", "base_stage_width=124 mm",
                "--param", "base_stage_thickness=19 mm",
                "--save", str(g6_sc),
                "--results", "--json-out", str(g6_json_out),
            ],
            capture_output=True, text=True, timeout=300,
        )
        if proc_g6.returncode != 0:
            raise RuntimeError(f"Gate 6 recompute failed:\n{proc_g6.stderr}\n{proc_g6.stdout[:1000]}")
        g6_payload = json.loads(g6_json_out.read_text(encoding="utf-8"))
        g6_res = g6_payload if isinstance(g6_payload, list) else g6_payload["results"]
        g6_meas = {b["name"]: b["bbox"] for b in g6_res[0]["bodies"]}
        g6_hits = _mod_overlaps(g6_res[1], xy_names)
        print(f"  Carrier BayKeys Z_max: {body_info['P2_XY_OpenDeck_Carrier']['bbox']['max'][2]:.2f} -> {g6_meas['P2_XY_OpenDeck_Carrier']['max'][2]:.2f}", flush=True)
        print(f"  Saddle X_max: {body_info['P2_XY_FrontRight_Saddle']['bbox']['max'][0]:.2f} -> {g6_meas['P2_XY_FrontRight_Saddle']['max'][0]:.2f} | "
              f"Z_min: {body_info['P2_XY_FrontRight_Saddle']['bbox']['min'][2]:.2f} -> {g6_meas['P2_XY_FrontRight_Saddle']['min'][2]:.2f}", flush=True)
        print(f"  ServoY_Mount X_max: {body_info['P2_XY_ServoY_Mount']['bbox']['max'][0]:.2f} -> {g6_meas['P2_XY_ServoY_Mount']['max'][0]:.2f}", flush=True)
        print(f"  Gate 6 Collisions: {len(g6_hits)}" + (f" -> {[(h['a'], h['b'], round(h['volume_mm3'], 3)) for h in g6_hits]}" if g6_hits else " (CLEAN!)"), flush=True)

        gate6_smoke = {
            "base_stage_width_after_mm": 124.0,
            "base_stage_thickness_after_mm": 19.0,
            "carrier_baykey_zmax_delta_mm": round(g6_meas["P2_XY_OpenDeck_Carrier"]["max"][2] - body_info["P2_XY_OpenDeck_Carrier"]["bbox"]["max"][2], 2),
            "saddle_xmax_delta_mm": round(g6_meas["P2_XY_FrontRight_Saddle"]["max"][0] - body_info["P2_XY_FrontRight_Saddle"]["bbox"]["max"][0], 2),
            "saddle_zmin_delta_mm": round(g6_meas["P2_XY_FrontRight_Saddle"]["min"][2] - body_info["P2_XY_FrontRight_Saddle"]["bbox"]["min"][2], 2),
            "servoy_xmax_delta_mm": round(g6_meas["P2_XY_ServoY_Mount"]["max"][0] - body_info["P2_XY_ServoY_Mount"]["bbox"]["max"][0], 2),
            "collisions": len(g6_hits),
        }
        dfm_summary = {
            "overall_status": dfm_rep.get("overall_status"),
            "parts": {p["body"]: p.get("counts", {}) for p in dfm_rep.get("parts", [])},
            "assembly_mating_issues": len(dfm_rep.get("assembly_issues", [])),
        }
        meta = build_xy_metadata(
            body_info,
            dfm_summary=dfm_summary,
            slew_audit={"nominal_with_gears": len(nom_hits)},
            gate6_smoke=gate6_smoke,
            sketch_hygiene={k: v for k, v in hyg.items() if k != "sketches"},
        )
        META_JSON.parent.mkdir(parents=True, exist_ok=True)
        META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"\nWrote `{META_JSON}` OK! Elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
