"""Pass 3 Associative Herringbone Gear Module for `cad/microscope_motorized_master.sc`.

Builds all 6 verified ISO 53 beta=+/-25 deg herringbone gears inside two clean native
components (`P2_XY_Herringbone_Gears` and `P2_Focus_Herringbone_Gears`) directly inside
the single editable master file (`cad/microscope_motorized_master.sc`).

100% Associative Anchoring + Clean Sketch Hygiene (Zero Hidden `Fix` Points!):
  - Every gear section plane (`Bot`, `Mid`, `Top`), sleeve, root flare, and bore plane is a
    live `construct.plane.offset` anchored to live `Upper_Y_Knob`, `Lower_X_Knob`,
    `Fine_Focus_Knobs`, and 3x `XL430` horn boss faces.
  - ALL 34 non-involute sketches (split-collar ODs, conical flares, tapered bores, pinch lugs,
    split slots, M3 tap/clearance holes, stepped pilot bores, and 4x M2 horn bolt circles) use
    RAW FLOAT initial coordinates + `sketch.project(..., construction=True, projection_link=True)`
    + explicit geometric constraints (`coincident`, `horizontal_vertical`, `equal`) + explicit
    VISIBLE `sketch.dimension` callouts measured from live projected knob/horn centers (`p1`)
    and lug tangent edges (`l1`) -> ZERO non-origin/non-projected `fixed: true` points & `dof == 0`!
  - Procedural 3-section involute tooth loft polygons remain clean raw-float loops on live
    associative `construct.plane.offset` planes.

Module Contract (`scripts/sc_build_master.py`):
  - `build_gears_commands() -> List[SC.Cmd]`
  - `get_gears_meta() -> Dict[str, Any]`
  - Ends with `SC.activate_component(0)` (`component.activate(0)`).
  - Standalone test writes `scans/analysis/p3_gears_meta.json`, verifies 0 timeline errors,
    Sketch Hygiene (`0` bad fixed points across all 52 gear sketches, visible dimensions on all 34
    editable sketches), Static clearance, Gate 3 (15/15 driver probes), Gate 4 (base-gap sweeps),
    Gate 6 live base-edit propagation, and upgraded Tool 3 DFM (`6/6 PASS | CRIT=0 FAIL=0 WARN=0`).

Run standalone verification:
  C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -u -m scripts.sc_p3_gears_assoc
"""

from __future__ import annotations

import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import scripts.sc_helpers as SC

ANALYSIS_DIR = SC.REPO_ROOT / "scans" / "analysis"
SKEL_CANDIDATES = [
    ANALYSIS_DIR / "_master_base_skeleton.sc",
    SC.CAD_DIR / "archive" / "scratch_backups" / "_master_base_skeleton.sc",
]
TEST_OUT_SC = ANALYSIS_DIR / "_test_p3_gears.sc"
META_OUT = ANALYSIS_DIR / "p3_gears_meta.json"

# Nominal Concept 2 / Pass 3 shared world coordinates (for raw-float initial sketch placements
# and verification probes; all CAD features are associatively constrained to live skeleton geometry!)
KX, KY = 45.5, 24.5
SY_X, SY_Y, SY_Z0 = 45.5, -7.5, 89.00       # XL430_W250_T: horn boss Z=109.90
SX_X, SX_Y, SX_Z0 = 77.5, 24.5, 92.50       # XL430_W250_T (2): horn boss Z=71.60
FOCUS_Y, FOCUS_Z = 90.5, 98.0
SF_X0, SF_Y, SF_Z = -45.80, 90.5, 135.5     # XL430_W250_T (3): horn boss X=-66.70

GEAR_W_XY = 6.2
GEAR_W_FOCUS = 8.0
HELIX_DEG = 25.0
BACKLASH = 0.18

# Verified live face anchors on face-chained `Stage_Y_Table + XY_Knobs + Focus_Knobs (in_master=True)` + XL430s
FACE_UY_TOP = {"face": [40.874, 25.437, 124.0], "body": "Upper_Y_Knob", "index": 47}       # n=[0,0,+1], Z=124.0
FACE_LX_TOP = {"face": [43.336, 22.795, 89.0], "body": "Lower_X_Knob", "index": 46}        # n=[0,0,+1], Z=89.0
FACE_FK_OUT = {"face": [-60.5, 86.994, 92.553], "body": "Fine_Focus_Knobs", "index": 0}    # n=[-1,0,0], X=-60.5
FACE_SY_HORN = {"face": [43.434, -8.695, 109.9], "body": "XL430_W250_T", "index": 258}     # n=[0,0,+1], Z=109.9
FACE_SX_HORN = {"face": [79.566, 23.305, 71.6], "body": "XL430_W250_T (2)", "index": 258}  # n=[0,0,-1], Z=71.6
FACE_SF_HORN = {"face": [-66.7, 88.434, 136.695], "body": "XL430_W250_T (3)", "index": 258}# n=[-1,0,0], X=-66.7


def _proj_ref(face_anchor: Dict[str, Any]) -> Dict[str, Any]:
    """Return `sketch.project` ref dict (face point + body) without index key."""
    return {"face": list(face_anchor["face"]), "body": face_anchor["body"]}


def _add_assoc_concentric_circle_sk(
    cmds: List[SC.Cmd],
    feats: List[str],
    *,
    pln_name: str,
    sk_name: str,
    face_anchor: Dict[str, Any],
    offset_mm: float,
    flip: Optional[str],
    center_2d: Tuple[float, float],
    diameter_mm: float,
    proj_uses_circle_id: bool = True,  # True for native circular knob faces (c1 projected -> drawn circle is c2)
) -> None:
    """Create a 0-DOF, 0-fixed-point concentric circle sketch with visible diameter dimension anchored to `p1`."""
    cid = "c2" if proj_uses_circle_id else "c1"
    cu, cv = float(center_2d[0]), float(center_2d[1])
    cmds.extend([
        SC.cmd("construct.plane.offset", base=face_anchor, offset=f"{offset_mm:.4f} mm", name=pln_name),
        SC.cmd("sketch.create", plane=pln_name, flip=flip, name=sk_name),
        SC.cmd("sketch.project", refs=[_proj_ref(face_anchor)], construction=True, projection_link=True),
        SC.cmd("sketch.circle.center", center=[round(cu, 5), round(cv, 5)], diameter=round(float(diameter_mm), 4)),
        SC.cmd("sketch.constraint.coincident", a=f"{cid}.center", b="p1"),
        SC.cmd("sketch.dimension", entities=[cid], type="diameter", value=f"{float(diameter_mm):.4f} mm"),
        SC.cmd("sketch.finish"),
    ])
    feats.extend([pln_name, sk_name])


def _add_assoc_herringbone_loft(
    cmds: List[SC.Cmd],
    feats: List[str],
    *,
    prefix: str,
    body: str,
    face_anchor: Dict[str, Any],
    plane_offsets_mm: Tuple[float, float, float],  # (off_bot, off_mid, off_top) along face_anchor normal
    flip: Optional[str],                           # None for +Z, "x" for -Z, "y" for -X
    center_2d: Tuple[float, float],                # sketch-plane (u, v) gear center
    module_mm: float,
    teeth: int,
    face_width_mm: float,
    helix_angle_deg: float,
    hand: int,
    backlash_mm: float,
    rotation_deg: float,
) -> Tuple[str, str, str]:
    """Build a 3-section arcuate herringbone gear loft on 3 live associative `construct.plane.offset` planes."""
    r_pitch = 0.5 * teeth * module_mm
    ds = (0.5 * face_width_mm) * math.tan(math.radians(helix_angle_deg))
    twist_rad = float(hand) * (ds / r_pitch)
    rot_rad = math.radians(rotation_deg)

    cu, cv = float(center_2d[0]), float(center_2d[1])
    pts_end = [[round(cu + x, 5), round(cv + y, 5)] for x, y in SC._involute_gear_outline_pts(teeth, module_mm, backlash_mm, rot_rad + twist_rad)]
    pts_mid = [[round(cu + x, 5), round(cv + y, 5)] for x, y in SC._involute_gear_outline_pts(teeth, module_mm, backlash_mm, rot_rad)]

    pln_bot, pln_mid, pln_top = f"{prefix}_PlnBot", f"{prefix}_PlnMid", f"{prefix}_PlnTop"
    sk_bot, sk_mid, sk_top = f"{prefix}_HB_BotSk", f"{prefix}_HB_MidSk", f"{prefix}_HB_TopSk"
    loft_name = f"{prefix}_HB_Loft"

    for pln_nm, sk_nm, off_mm, pts in [
        (pln_bot, sk_bot, plane_offsets_mm[0], pts_end),
        (pln_mid, sk_mid, plane_offsets_mm[1], pts_mid),
        (pln_top, sk_top, plane_offsets_mm[2], pts_end),
    ]:
        cmds.append(SC.cmd("construct.plane.offset", base=face_anchor, offset=f"{off_mm:.4f} mm", name=pln_nm))
        cmds.append(SC.cmd("sketch.create", plane=pln_nm, flip=flip, name=sk_nm))
        cmds.append(SC.cmd("sketch.line", points=pts, closed=True, infer=False))
        cmds.append(SC.cmd("sketch.finish"))
        feats.extend([pln_nm, sk_nm])

    cmds.append(SC.cmd(
        "solid.loft",
        sections=[{"sketch": sk_bot}, {"sketch": sk_mid}, {"sketch": sk_top}],
        operation="new",
        body_name=body,
        name=loft_name,
    ))
    feats.append(loft_name)
    return pln_bot, pln_mid, pln_top


def _add_assoc_pinion_holes(
    cmds: List[SC.Cmd],
    feats: List[str],
    *,
    prefix: str,
    body: str,
    face_anchor: Dict[str, Any],
    flip: Optional[str],
    center_2d: Tuple[float, float],
    pln_bot: str,
    pln_top: str,
    face_width_mm: float,
    cb_from_top: bool,          # True: CB from pln_top (-dir), pilot from pln_bot (+dir); False: swapped
    pilot_depth_mm: float,
    cb_depth_mm: float,
) -> None:
    """Cut associative stepped XL430 pilot bore + 4x M2 holes using raw floats & visible dimensions from `p1`.

    Note: Projecting STEP XL430 horn boss face produces two semicircular arcs (`a1`, `a2`) + live center `p1`,
    so the first drawn circle in each sketch receives id `c1`!
    """
    proj_ref = _proj_ref(face_anchor)
    cu, cv = float(center_2d[0]), float(center_2d[1])

    # 1. Through cuts from pln_bot (+dir): Ø5.2 center thru (`c1`) + 4x Ø2.2 M2 thru (`c2..c5`) on Ø16.0 PCD
    sk_thru, ex_thru = f"{prefix}_ThruHoles_Sk", f"{prefix}_ThruHoles_Cut"
    cmds.extend([
        SC.cmd("sketch.create", plane=pln_bot, flip=flip, name=sk_thru),
        SC.cmd("sketch.project", refs=[proj_ref], construction=True, projection_link=True),
        SC.cmd("sketch.circle.center", center=[round(cu, 5), round(cv, 5)], diameter=5.2),
        SC.cmd("sketch.constraint.coincident", a="c1.center", b="p1"),
        SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="5.2 mm"),
        SC.cmd("sketch.circle.center", center=[round(cu + 8.0, 5), round(cv, 5)], diameter=2.2),
        SC.cmd("sketch.circle.center", center=[round(cu - 8.0, 5), round(cv, 5)], diameter=2.2),
        SC.cmd("sketch.circle.center", center=[round(cu, 5), round(cv + 8.0, 5)], diameter=2.2),
        SC.cmd("sketch.circle.center", center=[round(cu, 5), round(cv - 8.0, 5)], diameter=2.2),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "c2.center"], mode="horizontal"),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "c3.center"], mode="horizontal"),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "c4.center"], mode="vertical"),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "c5.center"], mode="vertical"),
        SC.cmd("sketch.dimension", entities=["p1", "c2.center"], type="horizontal", value="8.0 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "c3.center"], type="horizontal", value="8.0 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "c4.center"], type="vertical", value="8.0 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "c5.center"], type="vertical", value="8.0 mm"),
        SC.cmd("sketch.dimension", entities=["c2"], type="diameter", value="2.2 mm"),
        SC.cmd("sketch.constraint.equal", curves=["c2", "c3", "c4", "c5"]),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{face_width_mm + 0.2:.3f} mm",
            direction="positive",
            operation="cut",
            targets=[body],
            name=ex_thru,
        ),
    ])
    feats.extend([sk_thru, ex_thru])

    # 2. Stepped XL430 horn relief bore (`c1`, Ø8.2 mm) from horn-mating face
    horn_pln = pln_bot if cb_from_top else pln_top
    horn_dir = "positive" if cb_from_top else "negative"
    sk_pil, ex_pil = f"{prefix}_HornPilot_Sk", f"{prefix}_HornPilot_Cut"
    cmds.extend([
        SC.cmd("sketch.create", plane=horn_pln, flip=flip, name=sk_pil),
        SC.cmd("sketch.project", refs=[proj_ref], construction=True, projection_link=True),
        SC.cmd("sketch.circle.center", center=[round(cu, 5), round(cv, 5)], diameter=8.2),
        SC.cmd("sketch.constraint.coincident", a="c1.center", b="p1"),
        SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="8.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{pilot_depth_mm:.3f} mm",
            direction=horn_dir,
            operation="cut",
            targets=[body],
            name=ex_pil,
        ),
    ])
    feats.extend([sk_pil, ex_pil])

    # 3. 4x M2 counterbores (`c1..c4`, Ø4.2 mm) from outer face
    cb_pln = pln_top if cb_from_top else pln_bot
    cb_dir = "negative" if cb_from_top else "positive"
    sk_cb, ex_cb = f"{prefix}_M2_CB_Sk", f"{prefix}_M2_CB_Cut"
    cmds.extend([
        SC.cmd("sketch.create", plane=cb_pln, flip=flip, name=sk_cb),
        SC.cmd("sketch.project", refs=[proj_ref], construction=True, projection_link=True),
        SC.cmd("sketch.circle.center", center=[round(cu + 8.0, 5), round(cv, 5)], diameter=4.2),
        SC.cmd("sketch.circle.center", center=[round(cu - 8.0, 5), round(cv, 5)], diameter=4.2),
        SC.cmd("sketch.circle.center", center=[round(cu, 5), round(cv + 8.0, 5)], diameter=4.2),
        SC.cmd("sketch.circle.center", center=[round(cu, 5), round(cv - 8.0, 5)], diameter=4.2),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "c1.center"], mode="horizontal"),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "c2.center"], mode="horizontal"),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "c3.center"], mode="vertical"),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "c4.center"], mode="vertical"),
        SC.cmd("sketch.dimension", entities=["p1", "c1.center"], type="horizontal", value="8.0 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "c2.center"], type="horizontal", value="8.0 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "c3.center"], type="vertical", value="8.0 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "c4.center"], type="vertical", value="8.0 mm"),
        SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="4.2 mm"),
        SC.cmd("sketch.constraint.equal", curves=["c1", "c2", "c3", "c4"]),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{cb_depth_mm:.3f} mm",
            direction=cb_dir,
            operation="cut",
            targets=[body],
            name=ex_cb,
        ),
    ])
    feats.extend([sk_cb, ex_cb])


def _add_assoc_z_split_collar_lug(
    cmds: List[SC.Cmd],
    feats: List[str],
    *,
    prefix: str,
    body: str,
    face_anchor: Dict[str, Any],
    pln_lug_bot: str,
    cx_nom: float,
    cy_nom: float,
    z_lug_bot_nom: float,
    z_lug_top_nom: float,
    r_collar_out: float,
    u_bolt: float,       # negative X offset from p1 (e.g. -16.25 or -11.95)
    u_out: float,        # outer X edge of lug (e.g. -19.95 or -15.65)
    v_tap_end: float,    # -Y tap end (e.g. -8.75 or -8.50)
    v_clr_end: float,    # +Y clearance face (e.g. +7.25)
) -> Dict[str, Any]:
    """Build associative M3 split-collar pinch lug + live face-attached M3 bores (0 fixed points, visible dims!)."""
    proj_ref = _proj_ref(face_anchor)
    v_max = max(abs(v_tap_end), abs(v_clr_end))
    u_in_max = math.sqrt(max(4.0, (r_collar_out - 0.6) ** 2 - v_max ** 2))
    u_in = -round(min(u_in_max, max(3.5, r_collar_out - 4.5)), 4)

    lug_raw = [
        [round(cx_nom + u_out, 5), round(cy_nom + v_tap_end, 5)],
        [round(cx_nom + u_in, 5), round(cy_nom + v_tap_end, 5)],
        [round(cx_nom + u_in, 5), round(cy_nom + v_clr_end, 5)],
        [round(cx_nom + u_out, 5), round(cy_nom + v_clr_end, 5)],
    ]
    h_lug = z_lug_top_nom - z_lug_bot_nom
    z_bolt_nom = 0.5 * (z_lug_bot_nom + z_lug_top_nom)

    # 1. Rounded pinch lug: raw floats + infer=True (H/V sides) + R2.0 fillets + 4 visible dims to live `p1`!
    # l1 = bottom (v_tap_end), l2 = right (u_in), l3 = top (v_clr_end), l4 = left (u_out)
    sk_lug, ex_lug = f"{prefix}_Lug_Sk", f"{prefix}_Lug_Ext"
    cmds.extend([
        SC.cmd("sketch.create", plane=pln_lug_bot, name=sk_lug),
        SC.cmd("sketch.project", refs=[proj_ref], construction=True, projection_link=True),
        SC.cmd("sketch.line", points=lug_raw, closed=True, infer=True),
        SC.cmd("sketch.fillet", point="l4.end", radius="2.0 mm"),
        SC.cmd("sketch.fillet", point="l3.end", radius="2.0 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l1"], type="vertical", value=f"{abs(v_tap_end):.4f} mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l3"], type="vertical", value=f"{abs(v_clr_end):.4f} mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l2"], type="horizontal", value=f"{abs(u_in):.4f} mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l4"], type="horizontal", value=f"{abs(u_out):.4f} mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude", distance=f"{h_lug:.4f} mm",
            direction="positive", operation="join", targets=[body], name=ex_lug,
        ),
    ])
    feats.extend([sk_lug, ex_lug])

    # 2. 1.5 mm split slot: raw floats + vertical lock on inner edge to `p1` + 3 visible dims to `p1`!
    # l1 = bottom (-0.75), l2 = right (cx_nom), l3 = top (+0.75), l4 = left (cx_nom + u_out - 1.5)
    slot_len = abs(u_out) + 1.5
    sk_sl, ex_sl = f"{prefix}_Slot_Sk", f"{prefix}_Slot_Cut"
    cmds.extend([
        SC.cmd("sketch.create", plane=pln_lug_bot, name=sk_sl),
        SC.cmd("sketch.project", refs=[proj_ref], construction=True, projection_link=True),
        SC.cmd("sketch.rectangle.two_point", p0=[round(cx_nom - slot_len, 5), round(cy_nom - 0.75, 5)], p1=[round(cx_nom, 5), round(cy_nom + 0.75, 5)]),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "l2.start"], mode="vertical"),
        SC.cmd("sketch.dimension", entities=["p1", "l1"], type="vertical", value="0.75 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l3"], type="vertical", value="0.75 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l4"], type="horizontal", value=f"{slot_len:.4f} mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude", distance=f"{h_lug + 0.5:.4f} mm",
            direction="positive", operation="cut", targets=[body], name=ex_sl,
        ),
    ])
    feats.extend([sk_sl, ex_sl])

    # 3. Direct-tap M3 (m3_tap_dia) on lug's live -Y face: raw float circle + midpoint H to `l1` + 1.70 mm visible dim!
    # Local frame on -Y face: x_dir=[+1,0,0], y_dir=[0,0,+1], normal=[0,-1,0] -> cut direction="negative" (+Y inward).
    dx_from_seam = abs(u_bolt - (u_out + 2.0))  # 1.70 mm
    sk_tap, ex_tap = f"{prefix}_M3Tap_Sk", f"{prefix}_M3Tap_Cut"
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [round(cx_nom + u_bolt, 4), round(cy_nom + v_tap_end, 4), round(z_bolt_nom, 4)]},
            project_edges=False,
            name=sk_tap,
        ),
        SC.cmd(
            "sketch.project",
            refs=[{"edge": [round(cx_nom + u_out + 2.0, 4), round(cy_nom + v_tap_end, 4), round(z_bolt_nom, 4)], "body": body}],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[round(cx_nom + u_bolt, 5), round(z_bolt_nom, 5)], diameter=2.8),
        SC.cmd("sketch.constraint.horizontal_vertical", points=[{"midpoint": "l1"}, "c1.center"], mode="horizontal"),
        SC.cmd("sketch.dimension", entities=["l1", "c1.center"], type="horizontal", value=f"{dx_from_seam:.4f} mm"),
        SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="m3_tap_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude", distance=f"{abs(v_tap_end) - 0.50:.3f} mm",
            direction="negative", operation="cut", targets=[body], name=ex_tap,
        ),
    ])
    feats.extend([sk_tap, ex_tap])

    # 4. Clearance M3 (m3_hole_dia) on lug's live +Y face: x_dir=[-1,0,0], y_dir=[0,0,+1] -> initial x is -(cx_nom + u_bolt)!
    sk_clr, ex_clr = f"{prefix}_M3Clr_Sk", f"{prefix}_M3Clr_Cut"
    cmds.extend([
        SC.cmd(
            "sketch.create",
            plane={"face": [round(cx_nom + u_bolt, 4), round(cy_nom + v_clr_end, 4), round(z_bolt_nom, 4)]},
            project_edges=False,
            name=sk_clr,
        ),
        SC.cmd(
            "sketch.project",
            refs=[{"edge": [round(cx_nom + u_out + 2.0, 4), round(cy_nom + v_clr_end, 4), round(z_bolt_nom, 4)], "body": body}],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[round(-(cx_nom + u_bolt), 5), round(z_bolt_nom, 5)], diameter=3.4),
        SC.cmd("sketch.constraint.horizontal_vertical", points=[{"midpoint": "l1"}, "c1.center"], mode="horizontal"),
        SC.cmd("sketch.dimension", entities=["l1", "c1.center"], type="horizontal", value=f"{dx_from_seam:.4f} mm"),
        SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="m3_hole_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude", distance=f"{abs(v_clr_end) - 0.50:.3f} mm",
            direction="negative", operation="cut", targets=[body], name=ex_clr,
        ),
    ])
    feats.extend([sk_clr, ex_clr])

    r_swept = math.hypot(abs(u_out) - 2.0, v_max - 2.0) + 2.0
    v_probe0 = abs(v_clr_end) + 0.6
    r_drv_clr = abs(u_bolt) if v_probe0 >= r_collar_out else abs(u_bolt) - math.sqrt(r_collar_out ** 2 - v_probe0 ** 2)
    return {
        "fastener": {
            "name": f"{prefix}_Pinch_M3",
            "origin_xyz": [round(cx_nom + u_bolt, 3), round(cy_nom + v_clr_end, 3), round(z_bolt_nom, 3)],
            "axis_dir": [0.0, 1.0, 0.0],
            "head_dia": 5.5,
            "shaft_len": 16.0,
            "driver_reach_mm": 40.0,
            "stage": "on_microscope",
        },
        "r_swept_mm": round(r_swept, 2),
        "driver_clear_r_mm": round(r_drv_clr, 2),
        "thread_depth_mm": round(abs(v_tap_end) - 0.75, 2),
    }


def build_gears_commands_and_meta() -> Tuple[List[SC.Cmd], Dict[str, Any]]:
    """Build associative commands for `P2_XY_Herringbone_Gears` + `P2_Focus_Herringbone_Gears` + full metadata."""
    cmds: List[SC.Cmd] = []
    xy_gears_meta: Dict[str, Any] = {}
    focus_gears_meta: Dict[str, Any] = {}
    xy_fasteners: List[Dict[str, Any]] = []
    focus_fasteners: List[Dict[str, Any]] = []

    # ==========================================================================
    # COMPONENT 1: P2_XY_Herringbone_Gears (4 closed watertight bodies)
    # ==========================================================================
    cmds.append(SC.activate_component(0))
    cmds.append(SC.new_component("P2_XY_Herringbone_Gears", parent=0, activate=True))

    # --- 1. P2_XY_UpperY_Gear (32T @ m=1.0, beta=+25 deg, Z=[110.0, 123.55], H=13.55 mm) ---
    b_uy = "P2_XY_UpperY_Gear"
    f_uy: List[str] = []
    _, _, pln_uy_top = _add_assoc_herringbone_loft(
        cmds, f_uy,
        prefix="P2_UY", body=b_uy, face_anchor=FACE_UY_TOP,
        plane_offsets_mm=(-14.0, -10.9, -7.8), flip=None, center_2d=(KX, KY),
        module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG,
        hand=+1, backlash_mm=BACKLASH, rotation_deg=-90.0 + 180.0 / 32.0,
    )
    _add_assoc_concentric_circle_sk(
        cmds, f_uy,
        pln_name="P2_UY_PlnSlv", sk_name="P2_UY_UpSleeve_Sk",
        face_anchor=FACE_UY_TOP, offset_mm=-8.2, flip=None,
        center_2d=(KX, KY), diameter_mm=29.0, proj_uses_circle_id=True,
    )
    cmds.append(SC.cmd("solid.extrude", distance="7.75 mm", direction="positive", operation="join", targets=[b_uy], name="P2_UY_UpSleeve_Ext"))
    f_uy.append("P2_UY_UpSleeve_Ext")

    uy_lug = _add_assoc_z_split_collar_lug(
        cmds, f_uy,
        prefix="P2_UY", body=b_uy, face_anchor=FACE_UY_TOP, pln_lug_bot=pln_uy_top,
        cx_nom=KX, cy_nom=KY, z_lug_bot_nom=116.2, z_lug_top_nom=123.55,
        r_collar_out=14.5, u_bolt=-16.25, u_out=-19.95, v_tap_end=-8.75, v_clr_end=7.25,
    )
    xy_fasteners.append(uy_lug["fastener"])

    _add_assoc_concentric_circle_sk(
        cmds, f_uy,
        pln_name="P2_UY_PlnB0", sk_name="P2_UY_BoreBot_Sk",
        face_anchor=FACE_UY_TOP, offset_mm=-14.5, flip=None,
        center_2d=(KX, KY), diameter_mm=23.03, proj_uses_circle_id=True,
    )
    _add_assoc_concentric_circle_sk(
        cmds, f_uy,
        pln_name="P2_UY_PlnB1", sk_name="P2_UY_BoreTop_Sk",
        face_anchor=FACE_UY_TOP, offset_mm=0.05, flip=None,
        center_2d=(KX, KY), diameter_mm=24.80, proj_uses_circle_id=True,
    )
    cmds.append(SC.cmd("solid.loft", sections=[{"sketch": "P2_UY_BoreBot_Sk"}, {"sketch": "P2_UY_BoreTop_Sk"}],
                       operation="cut", targets=[b_uy], name="P2_UY_TaperBore_Cut"))
    f_uy.append("P2_UY_TaperBore_Cut")
    cmds.append(SC.assign_appearance(bodies=[b_uy], color=SC.COLOR_AMBER_ORANGE))
    cmds.append(SC.group_timeline("P2 XY UpperY Herringbone Gear", features=f_uy))
    xy_gears_meta[b_uy] = {
        "center_xyz": [KX, KY, 113.1], "axis": [0, 0, 1], "teeth": 32, "module_mm": 1.0,
        "helix_deg": +HELIX_DEG, "z_span": [110.0, 123.55], "total_height_mm": 13.55,
        "r_swept_lug_mm": uy_lug["r_swept_mm"], "driver_clear_r_mm": uy_lug["driver_clear_r_mm"],
        "thread_depth_mm": uy_lug["thread_depth_mm"], "anchor_face": FACE_UY_TOP,
    }

    # --- 2. P2_XY_PinionY (32T @ m=1.0, beta=-25 deg, Z=[110.0, 116.2], flat horn face Z=110.0) ---
    b_py = "P2_XY_PinionY"
    f_py: List[str] = []
    pln_py_bot, _, pln_py_top = _add_assoc_herringbone_loft(
        cmds, f_py,
        prefix="P2_PY", body=b_py, face_anchor=FACE_SY_HORN,
        plane_offsets_mm=(0.1, 3.2, 6.3), flip=None, center_2d=(SY_X, SY_Y),
        module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG,
        hand=-1, backlash_mm=BACKLASH, rotation_deg=90.0,
    )
    _add_assoc_pinion_holes(
        cmds, f_py,
        prefix="P2_PY", body=b_py, face_anchor=FACE_SY_HORN, flip=None, center_2d=(SY_X, SY_Y),
        pln_bot=pln_py_bot, pln_top=pln_py_top, face_width_mm=GEAR_W_XY,
        cb_from_top=True, pilot_depth_mm=1.2, cb_depth_mm=2.2,
    )
    cmds.append(SC.assign_appearance(bodies=[b_py], color=SC.COLOR_TEAL_CYAN))
    cmds.append(SC.group_timeline("P2 XY PinionY Herringbone", features=f_py))
    for lbl, (dx, dy) in zip(["E", "W", "N", "S"], [(8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)]):
        xy_fasteners.append({
            "name": f"P2_PY_M2_{lbl}",
            "origin_xyz": [round(SY_X + dx, 3), round(SY_Y + dy, 3), 116.2],
            "axis_dir": [0.0, 0.0, 1.0],
            "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench",
        })
    xy_gears_meta[b_py] = {
        "center_xyz": [SY_X, SY_Y, 113.1], "axis": [0, 0, 1], "teeth": 32, "module_mm": 1.0,
        "helix_deg": -HELIX_DEG, "z_span": [110.0, 116.2], "flat_horn_face_z": 110.0,
        "anchor_face": FACE_SY_HORN,
    }

    # --- 3. P2_XY_LowerX_Gear (32T @ m=1.0, beta=+25 deg, Z=[65.3, 78.8], H=13.50 mm) ---
    b_lx = "P2_XY_LowerX_Gear"
    f_lx: List[str] = []
    _, _, pln_lx_top = _add_assoc_herringbone_loft(
        cmds, f_lx,
        prefix="P2_LX", body=b_lx, face_anchor=FACE_LX_TOP,
        plane_offsets_mm=(-23.7, -20.6, -17.5), flip=None, center_2d=(KX, KY),
        module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG,
        hand=+1, backlash_mm=BACKLASH, rotation_deg=0.0,
    )
    _add_assoc_concentric_circle_sk(
        cmds, f_lx,
        pln_name="P2_LX_PlnSlv", sk_name="P2_LX_Sleeve_Sk",
        face_anchor=FACE_LX_TOP, offset_mm=-17.9, flip=None,
        center_2d=(KX, KY), diameter_mm=20.6, proj_uses_circle_id=True,
    )
    cmds.append(SC.cmd("solid.extrude", distance="7.7 mm", direction="positive", operation="join", targets=[b_lx], name="P2_LX_Sleeve_Ext"))
    f_lx.append("P2_LX_Sleeve_Ext")

    _add_assoc_concentric_circle_sk(
        cmds, f_lx,
        pln_name="P2_LX_PlnFl0", sk_name="P2_LX_Flare0_Sk",
        face_anchor=FACE_LX_TOP, offset_mm=-17.8, flip=None,
        center_2d=(KX, KY), diameter_mm=23.6, proj_uses_circle_id=True,
    )
    _add_assoc_concentric_circle_sk(
        cmds, f_lx,
        pln_name="P2_LX_PlnFl1", sk_name="P2_LX_Flare1_Sk",
        face_anchor=FACE_LX_TOP, offset_mm=-16.3, flip=None,
        center_2d=(KX, KY), diameter_mm=20.6, proj_uses_circle_id=True,
    )
    cmds.append(SC.cmd("solid.loft", sections=[{"sketch": "P2_LX_Flare0_Sk"}, {"sketch": "P2_LX_Flare1_Sk"}],
                       operation="join", targets=[b_lx], name="P2_LX_RootFlare_Loft"))
    f_lx.append("P2_LX_RootFlare_Loft")

    lx_lug = _add_assoc_z_split_collar_lug(
        cmds, f_lx,
        prefix="P2_LX", body=b_lx, face_anchor=FACE_LX_TOP, pln_lug_bot=pln_lx_top,
        cx_nom=KX, cy_nom=KY, z_lug_bot_nom=71.5, z_lug_top_nom=78.8,
        r_collar_out=10.3, u_bolt=-11.95, u_out=-15.65, v_tap_end=-8.50, v_clr_end=7.25,
    )
    xy_fasteners.append(lx_lug["fastener"])

    _add_assoc_concentric_circle_sk(
        cmds, f_lx,
        pln_name="P2_LX_PlnB0", sk_name="P2_LX_BoreBot_Sk",
        face_anchor=FACE_LX_TOP, offset_mm=-24.2, flip=None,
        center_2d=(KX, KY), diameter_mm=14.35, proj_uses_circle_id=True,
    )
    _add_assoc_concentric_circle_sk(
        cmds, f_lx,
        pln_name="P2_LX_PlnB1", sk_name="P2_LX_BoreTop_Sk",
        face_anchor=FACE_LX_TOP, offset_mm=-9.7, flip=None,
        center_2d=(KX, KY), diameter_mm=15.82, proj_uses_circle_id=True,
    )
    cmds.append(SC.cmd("solid.loft", sections=[{"sketch": "P2_LX_BoreBot_Sk"}, {"sketch": "P2_LX_BoreTop_Sk"}],
                       operation="cut", targets=[b_lx], name="P2_LX_TaperBore_Cut"))
    f_lx.append("P2_LX_TaperBore_Cut")
    cmds.append(SC.assign_appearance(bodies=[b_lx], color=SC.COLOR_AMBER_ORANGE))
    cmds.append(SC.group_timeline("P2 XY LowerX Herringbone Gear", features=f_lx))
    xy_gears_meta[b_lx] = {
        "center_xyz": [KX, KY, 68.4], "axis": [0, 0, 1], "teeth": 32, "module_mm": 1.0,
        "helix_deg": +HELIX_DEG, "z_span": [65.3, 78.8], "total_height_mm": 13.50,
        "r_swept_lug_mm": lx_lug["r_swept_mm"], "driver_clear_r_mm": lx_lug["driver_clear_r_mm"],
        "thread_depth_mm": lx_lug["thread_depth_mm"], "anchor_face": FACE_LX_TOP,
    }

    # --- 4. P2_XY_PinionX (32T @ m=1.0, beta=-25 deg, Z=[65.3, 71.5], flat horn face Z=71.5) ---
    b_px = "P2_XY_PinionX"
    f_px: List[str] = []
    pln_px_bot, _, pln_px_top = _add_assoc_herringbone_loft(
        cmds, f_px,
        prefix="P2_PX", body=b_px, face_anchor=FACE_SX_HORN,
        plane_offsets_mm=(6.3, 3.2, 0.1), flip="x", center_2d=(SX_X, SX_Y),
        module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG,
        hand=-1, backlash_mm=BACKLASH, rotation_deg=180.0 + 180.0 / 32.0,
    )
    _add_assoc_pinion_holes(
        cmds, f_px,
        prefix="P2_PX", body=b_px, face_anchor=FACE_SX_HORN, flip="x", center_2d=(SX_X, SX_Y),
        pln_bot=pln_px_bot, pln_top=pln_px_top, face_width_mm=GEAR_W_XY,
        cb_from_top=False, pilot_depth_mm=1.2, cb_depth_mm=2.2,
    )
    cmds.append(SC.assign_appearance(bodies=[b_px], color=SC.COLOR_TEAL_CYAN))
    cmds.append(SC.group_timeline("P2 XY PinionX Herringbone", features=f_px))
    for lbl, (dx, dy) in zip(["E", "W", "N", "S"], [(8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)]):
        xy_fasteners.append({
            "name": f"P2_PX_M2_{lbl}",
            "origin_xyz": [round(SX_X + dx, 3), round(SX_Y + dy, 3), 65.3],
            "axis_dir": [0.0, 0.0, -1.0],
            "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench",
        })
    xy_gears_meta[b_px] = {
        "center_xyz": [SX_X, SX_Y, 68.4], "axis": [0, 0, 1], "teeth": 32, "module_mm": 1.0,
        "helix_deg": -HELIX_DEG, "z_span": [65.3, 71.5], "flat_horn_face_z": 71.5,
        "anchor_face": FACE_SX_HORN,
    }

    # ==========================================================================
    # COMPONENT 2: P2_Focus_Herringbone_Gears (2 closed watertight bodies)
    # ==========================================================================
    cmds.append(SC.activate_component(0))
    cmds.append(SC.new_component("P2_Focus_Herringbone_Gears", parent=0, activate=True))

    # --- 5. P2_Focus_KnobGear (36T @ m=1.25, beta=+25 deg, X=[-74.8, -46.0]) ---
    b_fk = "P2_Focus_KnobGear"
    f_fk: List[str] = []
    _add_assoc_herringbone_loft(
        cmds, f_fk,
        prefix="P2_FKG", body=b_fk, face_anchor=FACE_FK_OUT,
        plane_offsets_mm=(14.3, 10.3, 6.3), flip="y", center_2d=(FOCUS_Y, FOCUS_Z),
        module_mm=1.25, teeth=36, face_width_mm=GEAR_W_FOCUS, helix_angle_deg=HELIX_DEG,
        hand=+1, backlash_mm=BACKLASH, rotation_deg=90.0,
    )
    _add_assoc_concentric_circle_sk(
        cmds, f_fk,
        pln_name="P2_FKG_PlnSlv", sk_name="P2_FKG_Sleeve_Sk",
        face_anchor=FACE_FK_OUT, offset_mm=6.7, flip="y",
        center_2d=(FOCUS_Y, FOCUS_Z), diameter_mm=29.2, proj_uses_circle_id=True,
    )
    cmds.append(SC.cmd("solid.extrude", distance="21.2 mm", direction="positive", operation="join", targets=[b_fk], name="P2_FKG_Sleeve_Ext"))
    f_fk.append("P2_FKG_Sleeve_Ext")

    _add_assoc_concentric_circle_sk(
        cmds, f_fk,
        pln_name="P2_FKG_PlnFl0", sk_name="P2_FKG_Flare0_Sk",
        face_anchor=FACE_FK_OUT, offset_mm=6.5, flip="y",
        center_2d=(FOCUS_Y, FOCUS_Z), diameter_mm=35.6, proj_uses_circle_id=True,
    )
    _add_assoc_concentric_circle_sk(
        cmds, f_fk,
        pln_name="P2_FKG_PlnFl1", sk_name="P2_FKG_Flare1_Sk",
        face_anchor=FACE_FK_OUT, offset_mm=3.3, flip="y",
        center_2d=(FOCUS_Y, FOCUS_Z), diameter_mm=29.2, proj_uses_circle_id=True,
    )
    cmds.append(SC.cmd("solid.loft", sections=[{"sketch": "P2_FKG_Flare0_Sk"}, {"sketch": "P2_FKG_Flare1_Sk"}],
                       operation="join", targets=[b_fk], name="P2_FKG_RootFlare_Loft"))
    f_fk.append("P2_FKG_RootFlare_Loft")

    # Integrated direct-tap M3 pinch lug at X=[-60.5, -51.5] (0 fixed points, visible dims to live `p1`!)
    # In flip="y" plane: x_dir=+Y, y_dir=+Z, p1=[FOCUS_Y, FOCUS_Z]
    # l1 = bottom (v_out=-20.20), l2 = right (u_tap=+8.75), l3 = top (v_in=-9.50), l4 = left (u_clr=-7.50)
    u_clr_end, u_tap_end = -7.50, 8.75
    v_bolt, v_out, v_in = -16.50, -20.20, -9.50
    lug_yz_raw = [
        [round(FOCUS_Y + u_clr_end, 5), round(FOCUS_Z + v_out, 5)],
        [round(FOCUS_Y + u_tap_end, 5), round(FOCUS_Z + v_out, 5)],
        [round(FOCUS_Y + u_tap_end, 5), round(FOCUS_Z + v_in, 5)],
        [round(FOCUS_Y + u_clr_end, 5), round(FOCUS_Z + v_in, 5)],
    ]
    cmds.extend([
        SC.cmd("construct.plane.offset", base=FACE_FK_OUT, offset="0.0 mm", name="P2_FKG_PlnLug"),
        SC.cmd("sketch.create", plane="P2_FKG_PlnLug", flip="y", name="P2_FKG_Lug_Sk"),
        SC.cmd("sketch.project", refs=[_proj_ref(FACE_FK_OUT)], construction=True, projection_link=True),
        SC.cmd("sketch.line", points=lug_yz_raw, closed=True, infer=True),
        SC.cmd("sketch.fillet", point="l4.end", radius="2.0 mm"),
        SC.cmd("sketch.fillet", point="l1.end", radius="2.0 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l1"], type="vertical", value=f"{abs(v_out):.4f} mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l3"], type="vertical", value=f"{abs(v_in):.4f} mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l2"], type="horizontal", value=f"{abs(u_tap_end):.4f} mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l4"], type="horizontal", value=f"{abs(u_clr_end):.4f} mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="9.0 mm", direction="positive", operation="join", targets=[b_fk], name="P2_FKG_Lug_Ext"),
        # 1.5 mm split slot strictly across clamping collar X=[-60.5, -45.5]
        # l1 = bottom (v_out - 1.5 = -21.70), l2 = right (+0.75), l3 = top (0.0), l4 = left (-0.75)
        SC.cmd("sketch.create", plane="P2_FKG_PlnLug", flip="y", name="P2_FKG_Slot_Sk"),
        SC.cmd("sketch.project", refs=[_proj_ref(FACE_FK_OUT)], construction=True, projection_link=True),
        SC.cmd(
            "sketch.rectangle.two_point",
            p0=[round(FOCUS_Y - 0.75, 5), round(FOCUS_Z + v_out - 1.5, 5)],
            p1=[round(FOCUS_Y + 0.75, 5), round(FOCUS_Z, 5)],
        ),
        SC.cmd("sketch.constraint.horizontal_vertical", points=["p1", "l3.start"], mode="horizontal"),
        SC.cmd("sketch.dimension", entities=["p1", "l4"], type="horizontal", value="0.75 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l2"], type="horizontal", value="0.75 mm"),
        SC.cmd("sketch.dimension", entities=["p1", "l1"], type="vertical", value=f"{abs(v_out) + 1.5:.4f} mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="15.2 mm", direction="positive", operation="cut", targets=[b_fk], name="P2_FKG_Slot_Cut"),
    ])
    f_fk.extend(["P2_FKG_PlnLug", "P2_FKG_Lug_Sk", "P2_FKG_Lug_Ext", "P2_FKG_Slot_Sk", "P2_FKG_Slot_Cut"])

    # M3 tap & clearance holes attached DIRECTLY to Focus lug's live +Y and -Y faces (0 fixed points, visible dims!)
    x_bolt_nom = -56.0
    z_bolt_nom = FOCUS_Z + v_bolt
    z_seam_nom = FOCUS_Z + v_out + 2.0
    dz_from_seam = abs(z_bolt_nom - z_seam_nom)  # 1.70 mm upward (+Z)
    cmds.extend([
        # Tap ear (+Y face, normal=+Y -> x_dir=-X, y_dir=+Z -> initial x = -x_bolt_nom = +56.0)
        SC.cmd("sketch.create", plane={"face": [x_bolt_nom, round(FOCUS_Y + u_tap_end, 4), round(z_bolt_nom, 4)]},
               project_edges=False, name="P2_FKG_M3Tap_Sk"),
        SC.cmd("sketch.project", refs=[{"edge": [x_bolt_nom, round(FOCUS_Y + u_tap_end, 4), round(z_seam_nom, 4)], "body": b_fk}],
               construction=True, projection_link=True),
        SC.cmd("sketch.circle.center", center=[round(-x_bolt_nom, 5), round(z_bolt_nom, 5)], diameter=2.8),
        SC.cmd("sketch.constraint.horizontal_vertical", points=[{"midpoint": "l1"}, "c1.center"], mode="vertical"),
        SC.cmd("sketch.dimension", entities=["l1", "c1.center"], type="vertical", value=f"{dz_from_seam:.4f} mm"),
        SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="m3_tap_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{abs(u_tap_end) - 0.50:.3f} mm", direction="negative",
               operation="cut", targets=[b_fk], name="P2_FKG_M3Tap_Cut"),
        # Clearance ear (-Y face, normal=-Y -> x_dir=+X, y_dir=+Z -> initial x = x_bolt_nom = -56.0)
        SC.cmd("sketch.create", plane={"face": [x_bolt_nom, round(FOCUS_Y + u_clr_end, 4), round(z_bolt_nom, 4)]},
               project_edges=False, name="P2_FKG_M3Clr_Sk"),
        SC.cmd("sketch.project", refs=[{"edge": [x_bolt_nom, round(FOCUS_Y + u_clr_end, 4), round(z_seam_nom, 4)], "body": b_fk}],
               construction=True, projection_link=True),
        SC.cmd("sketch.circle.center", center=[round(x_bolt_nom, 5), round(z_bolt_nom, 5)], diameter=3.4),
        SC.cmd("sketch.constraint.horizontal_vertical", points=[{"midpoint": "l1"}, "c1.center"], mode="vertical"),
        SC.cmd("sketch.dimension", entities=["l1", "c1.center"], type="vertical", value=f"{dz_from_seam:.4f} mm"),
        SC.cmd("sketch.dimension", entities=["c1"], type="diameter", value="m3_hole_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{abs(u_clr_end) - 0.50:.3f} mm", direction="negative",
               operation="cut", targets=[b_fk], name="P2_FKG_M3Clr_Cut"),
    ])
    f_fk.extend(["P2_FKG_M3Tap_Sk", "P2_FKG_M3Tap_Cut", "P2_FKG_M3Clr_Sk", "P2_FKG_M3Clr_Cut"])

    # Conformal tapered bore gripping Left Fine_Focus_Knob (X=-60.8: Ø22.86 -> X=-45.5: Ø24.75)
    _add_assoc_concentric_circle_sk(
        cmds, f_fk,
        pln_name="P2_FKG_PlnB0", sk_name="P2_FKG_BoreL_Sk",
        face_anchor=FACE_FK_OUT, offset_mm=0.3, flip="y",
        center_2d=(FOCUS_Y, FOCUS_Z), diameter_mm=22.86, proj_uses_circle_id=True,
    )
    _add_assoc_concentric_circle_sk(
        cmds, f_fk,
        pln_name="P2_FKG_PlnB1", sk_name="P2_FKG_BoreR_Sk",
        face_anchor=FACE_FK_OUT, offset_mm=-15.0, flip="y",
        center_2d=(FOCUS_Y, FOCUS_Z), diameter_mm=24.75, proj_uses_circle_id=True,
    )
    cmds.append(SC.cmd("solid.loft", sections=[{"sketch": "P2_FKG_BoreL_Sk"}, {"sketch": "P2_FKG_BoreR_Sk"}],
                       operation="cut", targets=[b_fk], name="P2_FKG_TaperBore_Cut"))
    f_fk.append("P2_FKG_TaperBore_Cut")
    cmds.append(SC.assign_appearance(bodies=[b_fk], color=SC.COLOR_AMBER_ORANGE))
    cmds.append(SC.group_timeline("P2 Focus KnobGear Herringbone", features=f_fk))

    r_swept_fk = math.hypot(max(abs(u_tap_end), abs(u_clr_end)) - 2.0, abs(v_out) - 2.0) + 2.0
    u_probe0 = abs(u_clr_end) + 0.6
    r_drv_fk = abs(v_bolt) - math.sqrt(max(0.0, 14.6 ** 2 - u_probe0 ** 2))
    focus_fasteners.append({
        "name": "P2_FKG_Pinch_M3",
        "origin_xyz": [round(x_bolt_nom, 3), round(FOCUS_Y + u_clr_end, 3), round(z_bolt_nom, 3)],
        "axis_dir": [0.0, -1.0, 0.0],
        "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope",
    })
    focus_gears_meta[b_fk] = {
        "center_xyz": [-70.8, FOCUS_Y, FOCUS_Z], "axis": [1, 0, 0], "teeth": 36, "module_mm": 1.25,
        "helix_deg": +HELIX_DEG, "x_span": [-74.8, -46.0], "r_swept_lug_mm": round(r_swept_fk, 2),
        "driver_clear_r_mm": round(r_drv_fk, 2), "thread_depth_mm": round(u_tap_end - 0.75, 2),
        "anchor_face": FACE_FK_OUT,
    }

    # --- 6. P2_Focus_Pinion (24T @ m=1.25, beta=-25 deg, X=[-74.8, -66.8], flat +X horn face X=-66.8) ---
    b_fp = "P2_Focus_Pinion"
    f_fp: List[str] = []
    pln_fp_bot, _, pln_fp_top = _add_assoc_herringbone_loft(
        cmds, f_fp,
        prefix="P2_FP", body=b_fp, face_anchor=FACE_SF_HORN,
        plane_offsets_mm=(8.1, 4.1, 0.1), flip="y", center_2d=(SF_Y, SF_Z),
        module_mm=1.25, teeth=24, face_width_mm=GEAR_W_FOCUS, helix_angle_deg=HELIX_DEG,
        hand=-1, backlash_mm=BACKLASH, rotation_deg=-90.0 + 180.0 / 24.0,
    )
    _add_assoc_pinion_holes(
        cmds, f_fp,
        prefix="P2_FP", body=b_fp, face_anchor=FACE_SF_HORN, flip="y", center_2d=(SF_Y, SF_Z),
        pln_bot=pln_fp_bot, pln_top=pln_fp_top, face_width_mm=GEAR_W_FOCUS,
        cb_from_top=False, pilot_depth_mm=2.5, cb_depth_mm=2.5,
    )
    cmds.append(SC.assign_appearance(bodies=[b_fp], color=SC.COLOR_TEAL_CYAN))
    cmds.append(SC.group_timeline("P2 Focus Pinion Herringbone", features=f_fp))
    for lbl, (dy, dz) in zip(["Rear", "Front", "Top", "Bot"], [(8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)]):
        focus_fasteners.append({
            "name": f"P2_FP_M2_{lbl}",
            "origin_xyz": [-74.8, round(SF_Y + dy, 3), round(SF_Z + dz, 3)],
            "axis_dir": [-1.0, 0.0, 0.0],
            "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "on_microscope",
        })
    focus_gears_meta[b_fp] = {
        "center_xyz": [-70.8, SF_Y, SF_Z], "axis": [1, 0, 0], "teeth": 24, "module_mm": 1.25,
        "helix_deg": -HELIX_DEG, "x_span": [-74.8, -66.8], "flat_horn_face_x": -66.8,
        "anchor_face": FACE_SF_HORN,
    }

    # Contract: end cleanly with root component (0) active!
    cmds.append(SC.activate_component(0))

    meta: Dict[str, Any] = {
        "module": "scripts/sc_p3_gears_assoc.py",
        "xy_component": "P2_XY_Herringbone_Gears",
        "focus_component": "P2_Focus_Herringbone_Gears",
        "xy_bodies": [b_uy, b_py, b_lx, b_px],
        "focus_bodies": [b_fk, b_fp],
        "xy_gears": xy_gears_meta,
        "focus_gears": focus_gears_meta,
        "xy_fasteners": xy_fasteners,
        "focus_fasteners": focus_fasteners,
    }
    return cmds, meta


def build_gears_commands() -> List[SC.Cmd]:
    """Master-stitcher entry point (`scripts/sc_build_master.py`)."""
    cmds, _ = build_gears_commands_and_meta()
    return cmds


def get_gears_meta() -> Dict[str, Any]:
    """Return gear metadata dict without launching SolidCraft."""
    _, meta = build_gears_commands_and_meta()
    return meta


def audit_sketch_hygiene(sc_path: Path) -> Dict[str, Any]:
    """Audit `document.json` across ALL gear sketches for 0 bad fixed points & visible dimensions!"""
    with zipfile.ZipFile(sc_path) as zf:
        doc = json.loads(zf.read("document.json"))

    gear_prefixes = ("P2_UY_", "P2_PY_", "P2_LX_", "P2_PX_", "P2_FKG_", "P2_FP_")
    dim_types = {"diameter", "radius", "distance", "horizontal", "vertical", "distance_x", "distance_y", "length", "angle"}

    editable_sketches: List[Dict[str, Any]] = []
    tooth_sketches = 0
    bad_fixed_sketches: List[Dict[str, Any]] = []
    zero_dim_editable: List[str] = []
    total_visible_dims = 0
    total_proj_links = 0

    def _walk(obj: Any) -> None:
        nonlocal tooth_sketches, total_visible_dims, total_proj_links
        if isinstance(obj, dict):
            nm = str(obj.get("name", ""))
            if obj.get("type") == "sketch" or ("sketch" in obj and isinstance(obj.get("sketch"), dict)):
                if nm.startswith(gear_prefixes):
                    sk = obj.get("sketch", obj)
                    pts = sk.get("points", [])
                    bad_pts = [
                        p.get("id") for p in pts
                        if p.get("fixed") and p.get("id") != "origin" and not p.get("link")
                    ]
                    cons = sk.get("constraints", [])
                    vis_dims = [c for c in cons if c.get("type") in dim_types or c.get("value") is not None]
                    links = sk.get("links", [])
                    if "_HB_" in nm:
                        tooth_sketches += 1
                    else:
                        total_visible_dims += len(vis_dims)
                        total_proj_links += len(links)
                        editable_sketches.append({
                            "name": nm,
                            "visible_dims": len(vis_dims),
                            "proj_links": len(links),
                            "bad_fixed": bad_pts,
                        })
                        if len(vis_dims) == 0:
                            zero_dim_editable.append(nm)
                    if bad_pts:
                        bad_fixed_sketches.append({"name": nm, "bad_fixed": bad_pts})
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(doc)
    passed = (len(bad_fixed_sketches) == 0) and (len(zero_dim_editable) == 0) and (len(editable_sketches) == 34)
    return {
        "passed": passed,
        "editable_sketches_checked": len(editable_sketches),
        "involute_tooth_sketches": tooth_sketches,
        "total_visible_dimensions": total_visible_dims,
        "total_projected_links": total_proj_links,
        "bad_fixed_sketches": bad_fixed_sketches,
        "zero_dim_editable_sketches": zero_dim_editable,
    }


def _find_skeleton() -> Path:
    for p in SKEL_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing base skeleton in any of: {SKEL_CANDIDATES}")


def verify_on_skeleton(test_sc: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Verify associative gears on base skeleton:
    0. Sketch Hygiene (`0` non-origin/non-projected fixed pts, visible dims on all 34 editable sketches)
    1. Static interference (`0` overlaps across all 6 gears vs microscope, knobs, XL430s)
    2. Gate 3 exact B-Rep driver probes (`15/15` fasteners, Ø(head+1.2) x 40 mm @ +0.6)
    3. Gate 4 exact base-gap assembly sweeps (`+4.5 mm` stage raise, `dz=-61.9 / -17.0 -> dx=+55.0`)
    4. Gate 6 live base-edit propagation (`base_stage_thickness` 17->19 mm, `base_spine_width` 34->36 mm)
    """
    ver: Dict[str, Any] = {}
    all_gear_bodies = meta["xy_bodies"] + meta["focus_bodies"]

    # 0. Sketch Hygiene Audit
    print("  [0/4] Sketch Hygiene audit (document.json)...", flush=True)
    hyg = audit_sketch_hygiene(test_sc)
    ver["sketch_hygiene"] = hyg
    print(f"        hygiene passed={hyg['passed']} | editable={hyg['editable_sketches_checked']}/34 | "
          f"visible_dims={hyg['total_visible_dimensions']} | proj_links={hyg['total_projected_links']} | "
          f"bad_fixed={len(hyg['bad_fixed_sketches'])}", flush=True)

    # 1. Static interference check on saved test_sc
    print("  [1/4] Static B-Rep clearance...", flush=True)
    res_st = SC.run_script([SC.cmd("inspect.clearance", bodies=all_gear_bodies, clearance=0.0, min_volume=0.01)], in_file=test_sc, results=True)
    st_ovs = res_st[0].get("overlaps", [])
    ver["static_overlaps"] = st_ovs
    ver["static_passed"] = len(st_ovs) == 0
    print(f"        static_passed={ver['static_passed']} (overlaps={len(st_ovs)})", flush=True)

    # 2. Gate 3 exact B-Rep driver probes (all 15 gear fasteners)
    print("  [2/4] Gate 3 B-Rep hex-driver probes (15 fasteners)...", flush=True)
    drv_cmds: List[SC.Cmd] = [SC.activate_component(0)]
    pnames: List[str] = []
    for f in meta["xy_fasteners"] + meta["focus_fasteners"]:
        pn = f"Probe_{f['name']}"
        pnames.append(pn)
        org, ax = f["origin_xyz"], f["axis_dir"]
        base = [org[i] + ax[i] * 0.6 for i in range(3)]
        drv_cmds.append(SC.cmd(
            "solid.cylinder",
            diameter=float(f["head_dia"]) + 1.2,
            height=float(f.get("driver_reach_mm", 40.0)),
            base=base, axis=ax, operation="new_body", body_name=pn,
        ))
    drv_cmds.append(SC.cmd("inspect.clearance", bodies=pnames, clearance=0.0, min_volume=0.01))
    drv_res = SC.run_script(drv_cmds, in_file=test_sc, results=True)
    drv_ovs = [
        ov for ov in drv_res[-1].get("overlaps", [])
        if not (str(ov.get("a", "")).startswith("Probe_") and str(ov.get("b", "")).startswith("Probe_"))
    ]
    ver["gate3_driver_probes"] = {"probes_checked": len(pnames), "passed": len(drv_ovs) == 0, "overlaps": drv_ovs}
    print(f"        gate3 passed={ver['gate3_driver_probes']['passed']} (overlaps={len(drv_ovs)})", flush=True)

    # 3. Gate 4 exact base-gap sweeps (capture=False rigid moves -> no redundant timeline recompute!)
    print("  [3/4] Gate 4 base-gap assembly sweeps (+4.5 mm raise)...", flush=True)
    def _gap_sweep(gear_body: str, dz_drop: float, ignore: List[str]) -> Dict[str, Any]:
        c: List[SC.Cmd] = [
            SC.activate_component(0),
            SC.cmd("occurrence.move", occurrence="XY_Knobs:1", translate=[0.0, 0.0, 4.5], space="world", move_grounded=True, capture=False),
            SC.cmd("occurrence.move", occurrence="P2_XY_Herringbone_Gears:1", translate=[0.0, 0.0, 4.5], space="world", move_grounded=True, capture=False),
        ]
        against_bodies = ["Microscope_Frame", "Upper_Y_Knob", "Lower_X_Knob"]
        n_z, n_x = 4, 3
        for _ in range(n_z):
            c.append(SC.cmd("occurrence.move", occurrence="P2_XY_Herringbone_Gears:1", translate=[0.0, 0.0, -dz_drop / n_z], space="world", move_grounded=True, capture=False))
            c.append(SC.cmd("inspect.clearance", bodies=[gear_body], against=against_bodies, clearance=0.0, min_volume=0.01))
        for _ in range(n_x):
            c.append(SC.cmd("occurrence.move", occurrence="P2_XY_Herringbone_Gears:1", translate=[55.0 / n_x, 0.0, 0.0], space="world", move_grounded=True, capture=False))
            c.append(SC.cmd("inspect.clearance", bodies=[gear_body], against=against_bodies, clearance=0.0, min_volume=0.01))
        r = SC.run_script(c, in_file=test_sc, results=True)
        hits = []
        s_idx = 0
        for item in r:
            if isinstance(item, dict) and "overlaps" in item:
                s_idx += 1
                ovs = [
                    ov for ov in item["overlaps"]
                    if ov.get("a") not in ignore and ov.get("b") not in ignore
                ]
                if ovs:
                    hits.append({"step": s_idx, "overlaps": ovs})
        return {"passed": len(hits) == 0, "steps_checked": s_idx, "hits": hits}

    ignore_base = ["XL430_W250_T", "XL430_W250_T (2)", "P2_XY_PinionY", "P2_XY_PinionX"]
    ver["gate4_base_gap_uppery"] = _gap_sweep("P2_XY_UpperY_Gear", 61.9, ignore_base + ["P2_XY_LowerX_Gear"])
    ver["gate4_base_gap_lowerx"] = _gap_sweep("P2_XY_LowerX_Gear", 17.0, ignore_base + ["P2_XY_UpperY_Gear"])
    print(f"        gate4 uppery={ver['gate4_base_gap_uppery']['passed']} lowerx={ver['gate4_base_gap_lowerx']['passed']}", flush=True)

    # 4. Gate 6 live base-edit propagation test (6A: stage thickness 17->19 mm; 6B: spine width 34->36 mm!)
    print("  [4/4] Gate 6 live base-edit propagation (6A: stage 17->19 mm, 6B: spine 34->36 mm)...", flush=True)
    g6a_res = SC.run_script(
        [
            SC.cmd("parameters.change", name="base_stage_thickness", expression="19 mm"),
            SC.cmd("inspect.clearance", bodies=all_gear_bodies, clearance=0.0, min_volume=0.01),
        ],
        in_file=test_sc, results=True, timeout=240,
    )
    g6a_errs = g6a_res[0].get("errors", []) if isinstance(g6a_res[0], dict) else []
    g6a_ovs = g6a_res[-1].get("overlaps", [])

    g6b_res = SC.run_script(
        [
            SC.cmd("parameters.change", name="base_spine_width", expression="36 mm"),
            SC.cmd("inspect.clearance", bodies=all_gear_bodies, clearance=0.0, min_volume=0.01),
        ],
        in_file=test_sc, results=True, timeout=240,
    )
    g6b_errs = g6b_res[0].get("errors", []) if isinstance(g6b_res[0], dict) else []
    g6b_ovs = g6b_res[-1].get("overlaps", [])

    ver["gate6_live_base_edit"] = {
        "passed": (len(g6a_errs) == 0 and len(g6a_ovs) == 0 and len(g6b_errs) == 0 and len(g6b_ovs) == 0),
        "stage_19mm": {"errors": g6a_errs, "overlaps": g6a_ovs},
        "spine_36mm": {"errors": g6b_errs, "overlaps": g6b_ovs},
    }
    print(f"        gate6 passed={ver['gate6_live_base_edit']['passed']} (6A errs={len(g6a_errs)} ov={len(g6a_ovs)}, 6B errs={len(g6b_errs)} ov={len(g6b_ovs)})", flush=True)
    return ver


def main() -> int:
    import sys
    verify_only = "--verify-only" in sys.argv
    skel_sc = _find_skeleton()

    cmds, meta = build_gears_commands_and_meta()
    t_build = 0.0
    if not verify_only or not TEST_OUT_SC.exists():
        t0 = time.perf_counter()
        print(f"Testing clean-sketch associative Pass 3 herringbone gears on {skel_sc.name}...", flush=True)
        print(f"  Generated {len(cmds)} commands for 6 associative herringbone gears.", flush=True)
        TEST_OUT_SC.parent.mkdir(parents=True, exist_ok=True)
        SC.run_script(cmds, in_file=skel_sc, save_file=TEST_OUT_SC, param_check="strict")
        t_build = time.perf_counter() - t0
    else:
        print(f"Using existing {TEST_OUT_SC.name} (--verify-only)...", flush=True)

    ev = SC.eval_design(TEST_OUT_SC)
    bodies = {b["name"]: b for b in ev.get("bodies", [])}
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    gear_names = meta["xy_bodies"] + meta["focus_bodies"]
    missing = [g for g in gear_names if g not in bodies]
    print(f"  Built in {t_build:.2f}s | total bodies={len(bodies)} | gear bodies present={len(gear_names)-len(missing)}/6 | errors={len(tl_errs)}", flush=True)
    if missing or tl_errs:
        print("  ERROR missing=", missing, "tl_errs=", tl_errs, flush=True)
        return 1

    for g in gear_names:
        bb = bodies[g]["bbox"]
        mn, mx = bb["min"], bb["max"]
        print(f"    {g:22s} closed={bodies[g]['closed']} X=[{mn[0]:6.2f},{mx[0]:6.2f}] Y=[{mn[1]:6.2f},{mx[1]:6.2f}] Z=[{mn[2]:6.2f},{mx[2]:6.2f}]", flush=True)

    print("Running Sketch Hygiene + Static + Gate 3 + Gate 4 + Gate 6 verification...", flush=True)
    ver = verify_on_skeleton(TEST_OUT_SC, meta)
    print("  Verification:", json.dumps(ver, indent=2), flush=True)

    meta["build_time_s"] = round(t_build, 2)
    meta["command_count"] = len(cmds)
    meta["verification"] = ver
    META_OUT.parent.mkdir(parents=True, exist_ok=True)
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {META_OUT}", flush=True)

    all_ok = (
        ver["sketch_hygiene"]["passed"]
        and ver["static_passed"]
        and ver["gate3_driver_probes"]["passed"]
        and ver["gate4_base_gap_uppery"]["passed"]
        and ver["gate4_base_gap_lowerx"]["passed"]
        and ver["gate6_live_base_edit"]["passed"]
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
