"""Pass 2 (Concept 2 — Open Sculpted Plate + Herringbone Gears): Native Tier-1 Herringbone Gear Files.

Generates TWO clean bottom-up Tier-1 part files (`solidcraft-bottom-up/SKILL.md` — inserts Tier-0
`00_*.sc` references as `Ref_*` and strips ALL `Ref_*` via `solid.remove` at end of timeline):

  1. `cad/parts/02_xy_herringbone_gears.sc` -> 4 closed watertight bodies:
     - `P2_XY_UpperY_Gear` (Amber): 32T @ m=1.0 mm, beta=+25 deg, W=6.2 mm, Z=[110.0, 116.2] at (45.5, 24.5)
       + conformal 3.5-deg tapered split-collar sleeve (Z=[116.2, 123.55], total H=13.55 mm <= 13.60 mm to clear
       the 14.25 mm base-to-knob assembly gap!) + integrated direct-tap M3 (Ø2.8 mm x 8.0 mm, >=2.27 mm walls,
       1.5 mm split slot, R_swept <= 21.18 mm, R_driver_clear >= 4.06 mm) pinch lug with unobstructed +Y rear access.
     - `P2_XY_PinionY` (Teal-Cyan): 32T @ m=1.0 mm, beta=-25 deg, W=6.2 mm, Z=[110.0, 116.2] at (45.5, -7.5),
       flat horn-mating bottom face at Z=110.0 (+0.10 mm clear of XL430 horn), stepped Ø8.2x2.0 / Ø5.2 center bore,
       4x axis-aligned M2 clearance (Ø2.2 mm) + counterbore (Ø4.2 x 2.2 mm from +Z) on Ø16.0 PCD.
     - `P2_XY_LowerX_Gear` (Amber): 32T @ m=1.0 mm, beta=+25 deg, W=6.2 mm, Z=[65.3, 71.5] at (45.5, 24.5)
       + conformal tapered split-collar sleeve (Z=[71.5, 78.8], total H=13.50 mm <= 13.60 mm!) + integrated
       direct-tap M3 pinch lug at Z=[71.5, 78.8] (R_swept <= 17.12 mm -> clear of ServoX Wing & Servo X across
       ALL 360 deg, R_driver_clear >= 5.28 mm!).
     - `P2_XY_PinionX` (Teal-Cyan): 32T @ m=1.0 mm, beta=-25 deg, W=6.2 mm, Z=[65.3, 71.5] at (77.5, 24.5),
       flat horn-mating top face at Z=71.5 (+0.10 mm clear of XL430 horn), stepped Ø8.2x2.0 / Ø5.2 center bore,
       4x axis-aligned M2 clearance + counterbore (Ø4.2 x 2.2 mm from -Z) on Ø16.0 PCD.

  2. `cad/parts/02_focus_herringbone_gears.sc` -> 2 closed watertight bodies:
     - `P2_Focus_KnobGear` (Amber): 36T @ m=1.25 mm, beta=+25 deg, W=8.0 mm, X=[-74.8, -66.8] at (90.5, 98.0)
       + solid outboard hub (X=[-66.8, -60.8]) + conformal tapered split-collar sleeve gripping Left
       Fine_Focus_Knob (X=[-60.8, -46.0]) + integrated direct-tap M3 pinch lug at X=[-60.5, -51.5]
       (R_swept <= 21.41 mm, R_driver_clear >= 4.35 mm, open -Y front access!).
     - `P2_Focus_Pinion` (Teal-Cyan): 24T @ m=1.25 mm, beta=-25 deg, W=8.0 mm, X=[-74.8, -66.8] at (90.5, 135.5),
       flat horn-mating +X face at X=-66.8 (+0.10 mm clear of XL430 horn), stepped Ø8.2x2.5 / Ø5.2 center bore,
       4x axis-aligned M2 clearance + counterbore (from -X) on Ø16.0 PCD.

  3. `scans/analysis/p2_gears_meta.json`: exact M2/M3 fastener origins, axes, gear centers, ratios,
     swept radii, and 8-angle B-Rep mesh verification results for `@verifier`.

Run:
  C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_p2_herringbone_gears
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import scripts.sc_helpers as SC

OUT_XY_SC = SC.PARTS_DIR / "02_xy_herringbone_gears.sc"
OUT_FOCUS_SC = SC.PARTS_DIR / "02_focus_herringbone_gears.sc"
META_OUT = SC.REPO_ROOT / "scans" / "analysis" / "p2_gears_meta.json"

# Concept 2 exact shared coordinates (from sc_blockout_2.py & #138 / #140)
KX, KY = 45.5, 24.5
SY_X, SY_Y, SY_Z0 = 45.5, -7.5, 89.00       # Horn +Z at Z=109.90
SX_X, SX_Y, SX_Z0 = 77.5, 24.5, 92.50       # Horn -Z at Z=71.60
FOCUS_Y, FOCUS_Z = 90.5, 98.0
SF_X0, SF_Y, SF_Z = -45.80, 90.5, 135.5     # Horn -X at X=-66.70

GEAR_W_XY = 6.2
GEAR_W_FOCUS = 8.0
HELIX_DEG = 25.0
BACKLASH = 0.18


def _xy(z: float, ox: float = 0.0, oy: float = 0.0) -> Dict[str, Any]:
    return {"origin": [ox, oy, z], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz(y: float, ox: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """XZ plane: u=+X, v=+Z, normal=-Y (direction='negative' extrudes +Y)."""
    return {"origin": [ox, y, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz(x: float, oy: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """YZ plane: u=+Y, v=+Z, normal=+X."""
    return {"origin": [x, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _add_pinion_m2_holes_z(
    cmds: List[SC.Cmd],
    feats: List[str],
    *,
    prefix: str,
    body: str,
    cx: float,
    cy: float,
    z_bot: float,
    z_top: float,
    cb_from_top: bool,
    pilot_depth_mm: float = 1.2,
    cb_depth_mm: float = 2.2,
) -> List[Dict[str, Any]]:
    """Cut stepped XL430 center pilot relief (Ø8.2 x 1.2 horn side + Ø5.2 thru) & 4x individual M2 holes."""
    # Stepped center bore: Ø5.2 through (clears M2.5 horn screw!) + Ø8.2 x 1.2 mm relief on horn-mating face!
    # Leaves 3.30 mm solid radial wall to M2 Ø4.2 counterbores AND 5.00 mm >> 4.2 mm solid axial web inside W=6.2 mm!
    z_horn = z_bot if cb_from_top else z_top
    horn_dir = "positive" if cb_from_top else "negative"
    sk_c1, ex_c1 = f"{prefix}_CenterThru_Sk", f"{prefix}_CenterThru_Cut"
    sk_c2, ex_c2 = f"{prefix}_HornPilot_Sk", f"{prefix}_HornPilot_Cut"
    cmds.extend([
        SC.cmd("sketch.create", plane=_xy(z_bot - 0.2, cx, cy), name=sk_c1),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="5.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{(z_top - z_bot) + 0.4:.3f} mm",
               direction="positive", operation="cut", targets=[body], name=ex_c1),
        SC.cmd("sketch.create", plane=_xy(z_horn + (-0.1 if cb_from_top else 0.1), cx, cy), name=sk_c2),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="8.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{pilot_depth_mm + 0.1:.3f} mm",
               direction=horn_dir, operation="cut", targets=[body], name=ex_c2),
    ])
    feats.extend([sk_c1, ex_c1, sk_c2, ex_c2])

    pcd_pts = [(8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)]
    labels = ["E", "W", "N", "S"]
    z_cb_plane = (z_top + 0.1) if cb_from_top else (z_bot - 0.1)
    cb_dir = "negative" if cb_from_top else "positive"

    fasteners: List[Dict[str, Any]] = []
    for lbl, (dx, dy) in zip(labels, pcd_pts):
        # Individual feature per hole -> distinct B-Rep feature IDs (zero multi-hole stadium grouping!)
        sk_th, ex_th = f"{prefix}_M2_{lbl}_ThSk", f"{prefix}_M2_{lbl}_ThCut"
        sk_cb, ex_cb = f"{prefix}_M2_{lbl}_CBSk", f"{prefix}_M2_{lbl}_CBCut"
        cmds.extend([
            SC.cmd("sketch.create", plane=_xy(z_bot - 0.2, cx + dx, cy + dy), name=sk_th),
            SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="2.2 mm"),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance=f"{(z_top - z_bot) + 0.4:.3f} mm",
                   direction="positive", operation="cut", targets=[body], name=ex_th),
            SC.cmd("sketch.create", plane=_xy(z_cb_plane, cx + dx, cy + dy), name=sk_cb),
            SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="4.2 mm"),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance=f"{cb_depth_mm + 0.1:.3f} mm",
                   direction=cb_dir, operation="cut", targets=[body], name=ex_cb),
        ])
        feats.extend([sk_th, ex_th, sk_cb, ex_cb])
        fasteners.append({
            "name": f"{prefix}_M2_{lbl}",
            "origin_xyz": [round(cx + dx, 3), round(cy + dy, 3), round(z_top if cb_from_top else z_bot, 3)],
            "axis_dir": [0.0, 0.0, 1.0 if cb_from_top else -1.0],
            "head_dia": 3.8,
            "shaft_len": 8.0,
            "driver_reach_mm": 40.0,
            "stage": "bench",
        })
    return fasteners


def _add_pinion_m2_holes_x(
    cmds: List[SC.Cmd],
    feats: List[str],
    *,
    prefix: str,
    body: str,
    x_min: float,
    x_max: float,
    cy: float,
    cz: float,
) -> List[Dict[str, Any]]:
    """Cut stepped XL430 center pilot bore (Ø8.2 x 2.5 at +X horn face + Ø5.2 outer) & 4x individual M2 holes."""
    sk_c1, ex_c1 = f"{prefix}_CenterThru_Sk", f"{prefix}_CenterThru_Cut"
    sk_c2, ex_c2 = f"{prefix}_HornPilot_Sk", f"{prefix}_HornPilot_Cut"
    cmds.extend([
        SC.cmd("sketch.create", plane=_yz(x_min - 0.2, cy, cz), name=sk_c1),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="5.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{(x_max - x_min) + 0.4:.3f} mm",
               direction="positive", operation="cut", targets=[body], name=ex_c1),
        SC.cmd("sketch.create", plane=_yz(x_max + 0.1, cy, cz), name=sk_c2),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="8.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="2.6 mm",
               direction="negative", operation="cut", targets=[body], name=ex_c2),
    ])
    feats.extend([sk_c1, ex_c1, sk_c2, ex_c2])

    pcd_pts = [(8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)]
    labels = ["Rear", "Front", "Top", "Bot"]
    fasteners: List[Dict[str, Any]] = []
    for lbl, (dy, dz) in zip(labels, pcd_pts):
        sk_th, ex_th = f"{prefix}_M2_{lbl}_ThSk", f"{prefix}_M2_{lbl}_ThCut"
        sk_cb, ex_cb = f"{prefix}_M2_{lbl}_CBSk", f"{prefix}_M2_{lbl}_CBCut"
        cmds.extend([
            SC.cmd("sketch.create", plane=_yz(x_min - 0.2, cy + dy, cz + dz), name=sk_th),
            SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="2.2 mm"),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance=f"{(x_max - x_min) + 0.4:.3f} mm",
                   direction="positive", operation="cut", targets=[body], name=ex_th),
            SC.cmd("sketch.create", plane=_yz(x_min - 0.1, cy + dy, cz + dz), name=sk_cb),
            SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="4.2 mm"),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="2.6 mm",
                   direction="positive", operation="cut", targets=[body], name=ex_cb),
        ])
        feats.extend([sk_th, ex_th, sk_cb, ex_cb])
        fasteners.append({
            "name": f"{prefix}_M2_{lbl}",
            "origin_xyz": [round(x_min, 3), round(cy + dy, 3), round(cz + dz, 3)],
            "axis_dir": [-1.0, 0.0, 0.0],
            "head_dia": 3.8,
            "shaft_len": 8.0,
            "driver_reach_mm": 40.0,
            "stage": "on_microscope",
        })
    return fasteners


def _add_z_split_collar_lug(
    cmds: List[SC.Cmd],
    feats: List[str],
    *,
    prefix: str,
    body: str,
    cx: float,
    cy: float,
    z_lug_bot: float,
    z_lug_top: float,
    r_collar_out: float,
    u_bolt: float,       # negative X offset from cx (e.g. -16.25 or -11.95)
    u_out: float,        # outer X edge of lug (e.g. -19.95 or -15.65)
    v_tap_end: float,    # -Y tap end (e.g. -8.75 -> 8.0 mm thread from -0.75)
    v_clr_end: float,    # +Y clearance head face (e.g. +7.25 -> 6.5 mm ear from +0.75)
    slot_z_bot: float,
    slot_z_top: float,
) -> Dict[str, Any]:
    """Add a smooth rounded-corner direct-tap M3 pinch lug + 1.5 mm split slot on a Z-axis collar."""
    # Keep inner rectangle corners strictly inside the circular collar (r_collar_out - 0.6) so zero corners poke out!
    v_max = max(abs(v_tap_end), abs(v_clr_end))
    u_in_max = math.sqrt(max(4.0, (r_collar_out - 0.6) ** 2 - v_max ** 2))
    u_in = -min(u_in_max, max(3.5, r_collar_out - 4.5))
    lug_pts = [
        [u_out, v_tap_end],
        [u_in, v_tap_end],
        [u_in, v_clr_end],
        [u_out, v_clr_end],
    ]
    sk_lug = f"{prefix}_Lug_Sk"
    ex_lug = f"{prefix}_Lug_Ext"
    cmds.append(SC.cmd("sketch.create", plane=_xy(z_lug_bot, cx, cy), name=sk_lug))
    cmds.extend(SC.rounded_polygon_cmds(lug_pts, radii=[2.0, 0.0, 0.0, 2.0], constrain=False))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd(
        "solid.extrude", distance=f"{z_lug_top - z_lug_bot:.4f} mm",
        direction="positive", operation="join", targets=[body], name=ex_lug,
    ))
    feats.extend([sk_lug, ex_lug])

    # Cut 1.5 mm split slot cleanly from bore to past outer lug edge (strictly in collar zone — unbroken gear!)
    sk_sl = f"{prefix}_Slot_Sk"
    ex_sl = f"{prefix}_Slot_Cut"
    cmds.append(SC.cmd("sketch.create", plane=_xy(slot_z_bot, cx, cy), name=sk_sl))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[u_out - 1.5, -0.75], p1=[0.0, 0.75]))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd(
        "solid.extrude", distance=f"{(slot_z_top - slot_z_bot) + 0.5:.4f} mm",
        direction="positive", operation="cut", targets=[body], name=ex_sl,
    ))
    feats.extend([sk_sl, ex_sl])

    # Direct-tap M3 (Ø2.8 mm) through -Y tap ear AND clearance M3 (Ø3.4 mm) through +Y head ear
    z_bolt = 0.5 * (z_lug_bot + z_lug_top)
    sk_tap = f"{prefix}_M3Tap_Sk"
    ex_tap = f"{prefix}_M3Tap_Cut"
    # Plane normal is -Y -> direction="positive" extrudes -Y from v=-0.50 past v_tap_end!
    cmds.append(SC.cmd("sketch.create", plane=_xz(cy - 0.50, cx, z_bolt), name=sk_tap))
    cmds.append(SC.cmd("sketch.circle.center", center=[u_bolt, 0.0], diameter="m3_tap_dia"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd(
        "solid.extrude", distance=f"{abs(v_tap_end) + 0.5:.3f} mm",
        direction="positive", operation="cut", targets=[body], name=ex_tap,
    ))
    feats.extend([sk_tap, ex_tap])

    sk_clr = f"{prefix}_M3Clr_Sk"
    ex_clr = f"{prefix}_M3Clr_Cut"
    # Plane normal is -Y -> direction="negative" extrudes +Y from v=+0.50 past v_clr_end!
    cmds.append(SC.cmd("sketch.create", plane=_xz(cy + 0.50, cx, z_bolt), name=sk_clr))
    cmds.append(SC.cmd("sketch.circle.center", center=[u_bolt, 0.0], diameter="m3_hole_dia"))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd(
        "solid.extrude", distance=f"{abs(v_clr_end) + 0.5:.3f} mm",
        direction="negative", operation="cut", targets=[body], name=ex_clr,
    ))
    feats.extend([sk_clr, ex_clr])

    # Swept radius calculation for rounded outer corners (R=2.0) + exact cylindrical driver clearance radius
    r_swept = math.hypot(abs(u_out) - 2.0, v_max - 2.0) + 2.0
    v_probe0 = abs(v_clr_end) + 0.6
    r_drv_clr = abs(u_bolt) if v_probe0 >= r_collar_out else abs(u_bolt) - math.sqrt(r_collar_out ** 2 - v_probe0 ** 2)
    return {
        "fastener": {
            "name": f"{prefix}_Pinch_M3",
            "origin_xyz": [round(cx + u_bolt, 3), round(cy + v_clr_end, 3), round(z_bolt, 3)],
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


def build_xy_herringbone_commands(*, strip_refs: bool = True) -> Tuple[List[SC.Cmd], Dict[str, Any]]:
    """Build `cad/parts/02_xy_herringbone_gears.sc` (4 closed watertight herringbone gears)."""
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="02_XY_Herringbone_Gears"),
        SC.add_param("xy_gear_module", "1 mm", comment="XY herringbone gear module"),
        SC.add_param("xy_motor_teeth", "32", unit="", comment="XY pinion teeth"),
        SC.add_param("xy_knob_teeth", "32", unit="", comment="XY knob gear teeth"),
        SC.add_param("gear_face_width", f"{GEAR_W_XY} mm", comment="XY herringbone gear face width"),
        SC.add_param("helix_angle_deg", "25", unit="", comment="Herringbone helix angle (deg)"),
        SC.add_param("gear_backlash", "0.18 mm", comment="0.4 mm FDM tooth backlash"),
        SC.add_param("print_clearance", "0.25 mm", comment="0.4 mm FDM slip clearance"),
        SC.add_param("m3_hole_dia", "3.4 mm", comment="M3 clearance hole diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="Direct-tap M3 hole diameter"),
        # Tier-0 static context inserts (stripped cleanly via solid.remove at end!)
        SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_XY_Knobs"),
        SC.insert_design(
            SC.PARTS_DIR / "00_xl430_w250_t.sc",
            name="Ref_XL430_Y",
            matrix=[1, 0, 0, SY_X, 0, 1, 0, SY_Y, 0, 0, 1, SY_Z0],
        ),
        SC.insert_design(
            SC.PARTS_DIR / "00_xl430_w250_t.sc",
            name="Ref_XL430_X",
            matrix=[-1, 0, 0, SX_X, 0, 1, 0, SX_Y, 0, 0, -1, SX_Z0],
        ),
        SC.activate_component("root"),
    ]
    fasteners: List[Dict[str, Any]] = []
    gear_meta: Dict[str, Any] = {}

    def _collect(c_list: List[SC.Cmd], flist: List[str]) -> None:
        cmds.extend(c_list)
        for c in c_list:
            nm = c.get("params", {}).get("name")
            if nm and c["command"] in ("sketch.create", "solid.extrude", "solid.loft", "solid.fillet", "solid.chamfer"):
                flist.append(nm)

    # ==========================================================================
    # 1. P2_XY_UpperY_Gear (32T @ m=1.0, beta=+25 deg, Z=[110.0, 116.2], collar Z=[116.2, 123.55] -> H=13.55 mm!)
    # ==========================================================================
    b_uy = "P2_XY_UpperY_Gear"
    f_uy: List[str] = []
    # PinionY is at -Y relative to UpperY_Gear -> line of centers from UpperY to PinionY is -Y (-90 deg).
    # Put valley facing -Y -> tooth center at -90 + 180/32 = -84.375 deg, hand=+1!
    _collect(
        SC.build_herringbone_gear_cmds(
            "P2_UY",
            module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG,
            hand=+1, backlash_mm=BACKLASH,
            center=(KX, KY, 110.0), axis="+Z", rotation_deg=-90.0 + 180.0 / 32.0,
            operation="new", body_name=b_uy,
        ),
        f_uy,
    )
    # Upper clamping sleeve ONLY (no lower sleeve below Z=110.0 -> flat bed print + H=13.55 mm fits 14.25 mm base gap!)
    _collect([
        SC.cmd("sketch.create", plane=_xy(115.8, KX, KY), name="P2_UY_UpSleeve_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="29.0 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="7.75 mm", direction="positive", operation="join", targets=[b_uy], name="P2_UY_UpSleeve_Ext"),
    ], f_uy)

    # Integrated M3 pinch lug at Z=[116.2, 123.55] (7.35 mm tall -> 2.275 mm Z-wall around Ø2.8 tap, R_swept=21.18 <= 21.20,
    # R_driver_clear = 4.06 mm >> 3.35 mm probe, Z_probe_min = 116.525 > 116.20 gear face!)
    uy_lug = _add_z_split_collar_lug(
        cmds, f_uy,
        prefix="P2_UY", body=b_uy, cx=KX, cy=KY,
        z_lug_bot=116.2, z_lug_top=123.55,
        r_collar_out=14.5, u_bolt=-16.25, u_out=-19.95,
        v_tap_end=-8.75, v_clr_end=7.25,
        slot_z_bot=116.2, slot_z_top=123.55,
    )
    fasteners.append(uy_lug["fastener"])

    # Conformal 3.5-deg tapered bore gripping Upper_Y_Knob (Z=109.5: Ø23.03 -> Z=124.05: Ø24.80, +0.15 mm radial clear!)
    _collect([
        SC.cmd("sketch.create", plane=_xy(109.5, KX, KY), name="P2_UY_BoreBot_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="23.03 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("sketch.create", plane=_xy(124.05, KX, KY), name="P2_UY_BoreTop_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.80 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.loft", sections=[{"sketch": "P2_UY_BoreBot_Sk"}, {"sketch": "P2_UY_BoreTop_Sk"}],
               operation="cut", targets=[b_uy], name="P2_UY_TaperBore_Cut"),
    ], f_uy)

    cmds.append(SC.assign_appearance(bodies=[b_uy], color=SC.COLOR_AMBER_ORANGE))
    cmds.append(SC.group_timeline("P2 XY UpperY Herringbone Gear", features=f_uy))
    gear_meta[b_uy] = {
        "center_xyz": [KX, KY, 113.1], "axis": [0, 0, 1], "teeth": 32, "module_mm": 1.0,
        "helix_deg": +HELIX_DEG, "z_span": [110.0, 123.55], "total_height_mm": 13.55,
        "r_swept_lug_mm": uy_lug["r_swept_mm"], "driver_clear_r_mm": uy_lug["driver_clear_r_mm"],
        "thread_depth_mm": uy_lug["thread_depth_mm"],
    }

    # ==========================================================================
    # 2. P2_XY_PinionY (32T @ m=1.0, beta=-25 deg, Z=[110.0, 116.2], flat bottom horn face!)
    # ==========================================================================
    b_py = "P2_XY_PinionY"
    f_py: List[str] = []
    _collect(
        SC.build_herringbone_gear_cmds(
            "P2_PY",
            module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG,
            hand=-1, backlash_mm=BACKLASH,
            center=(SY_X, SY_Y, 110.0), axis="+Z", rotation_deg=90.0,
            bore_dia_mm=None, operation="new", body_name=b_py,
        ),
        f_py,
    )
    fasteners.extend(_add_pinion_m2_holes_z(
        cmds, f_py, prefix="P2_PY", body=b_py, cx=SY_X, cy=SY_Y, z_bot=110.0, z_top=116.2, cb_from_top=True,
    ))
    cmds.append(SC.assign_appearance(bodies=[b_py], color=SC.COLOR_TEAL_CYAN))
    cmds.append(SC.group_timeline("P2 XY PinionY Herringbone", features=f_py))
    gear_meta[b_py] = {
        "center_xyz": [SY_X, SY_Y, 113.1], "axis": [0, 0, 1], "teeth": 32, "module_mm": 1.0,
        "helix_deg": -HELIX_DEG, "z_span": [110.0, 116.2], "flat_horn_face_z": 110.0,
    }

    # ==========================================================================
    # 3. P2_XY_LowerX_Gear (32T @ m=1.0, beta=+25 deg, Z=[65.3, 71.5], collar Z=[71.5, 78.8] -> H=13.50 mm!)
    # ==========================================================================
    b_lx = "P2_XY_LowerX_Gear"
    f_lx: List[str] = []
    # PinionX is at +X relative to LowerX_Gear -> line of centers is +X (0 deg). Put tooth at 0.0 deg, hand=+1!
    _collect(
        SC.build_herringbone_gear_cmds(
            "P2_LX",
            module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG,
            hand=+1, backlash_mm=BACKLASH,
            center=(KX, KY, 65.3), axis="+Z", rotation_deg=0.0,
            operation="new", body_name=b_lx,
        ),
        f_lx,
    )
    # Upper clamping sleeve (Z=[71.1, 78.8], OD=20.6 mm -> 2.41 mm collar wall!) + 45-deg conical root flare into gear face!
    _collect([
        SC.cmd("sketch.create", plane=_xy(71.1, KX, KY), name="P2_LX_Sleeve_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="20.6 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="7.7 mm", direction="positive", operation="join", targets=[b_lx], name="P2_LX_Sleeve_Ext"),
        SC.cmd("sketch.create", plane=_xy(71.2, KX, KY), name="P2_LX_Flare0_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="23.6 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("sketch.create", plane=_xy(72.7, KX, KY), name="P2_LX_Flare1_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="20.6 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.loft", sections=[{"sketch": "P2_LX_Flare0_Sk"}, {"sketch": "P2_LX_Flare1_Sk"}],
               operation="join", targets=[b_lx], name="P2_LX_RootFlare_Loft"),
    ], f_lx)

    # Integrated direct-tap M3 pinch lug at Z=[71.5, 78.8] (7.30 mm tall -> 2.25 mm Z-wall around Ø2.8 tap,
    # R_swept=17.12 mm < 17.50 mm ServoX Wing X=63.0 across ALL 360 deg, R_driver_clear=5.28 mm >> 3.35 mm!)
    lx_lug = _add_z_split_collar_lug(
        cmds, f_lx,
        prefix="P2_LX", body=b_lx, cx=KX, cy=KY,
        z_lug_bot=71.5, z_lug_top=78.8,
        r_collar_out=10.3, u_bolt=-11.95, u_out=-15.65,
        v_tap_end=-8.50, v_clr_end=7.25,
        slot_z_bot=71.5, slot_z_top=78.8,
    )
    fasteners.append(lx_lug["fastener"])

    # Conformal tapered bore gripping Lower_X_Knob (Z=64.8: Ø14.35 -> Z=79.3: Ø15.82, +0.15 mm radial clear!)
    _collect([
        SC.cmd("sketch.create", plane=_xy(64.8, KX, KY), name="P2_LX_BoreBot_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="14.35 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("sketch.create", plane=_xy(79.3, KX, KY), name="P2_LX_BoreTop_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="15.82 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.loft", sections=[{"sketch": "P2_LX_BoreBot_Sk"}, {"sketch": "P2_LX_BoreTop_Sk"}],
               operation="cut", targets=[b_lx], name="P2_LX_TaperBore_Cut"),
    ], f_lx)

    cmds.append(SC.assign_appearance(bodies=[b_lx], color=SC.COLOR_AMBER_ORANGE))
    cmds.append(SC.group_timeline("P2 XY LowerX Herringbone Gear", features=f_lx))
    gear_meta[b_lx] = {
        "center_xyz": [KX, KY, 68.4], "axis": [0, 0, 1], "teeth": 32, "module_mm": 1.0,
        "helix_deg": +HELIX_DEG, "z_span": [65.3, 78.8], "total_height_mm": 13.50,
        "r_swept_lug_mm": lx_lug["r_swept_mm"], "driver_clear_r_mm": lx_lug["driver_clear_r_mm"],
        "thread_depth_mm": lx_lug["thread_depth_mm"],
    }

    # ==========================================================================
    # 4. P2_XY_PinionX (32T @ m=1.0, beta=-25 deg, Z=[65.3, 71.5], flat top horn face!)
    # ==========================================================================
    b_px = "P2_XY_PinionX"
    f_px: List[str] = []
    _collect(
        SC.build_herringbone_gear_cmds(
            "P2_PX",
            module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG,
            hand=-1, backlash_mm=BACKLASH,
            center=(SX_X, SX_Y, 65.3), axis="+Z", rotation_deg=180.0 + 180.0 / 32.0,
            bore_dia_mm=None, operation="new", body_name=b_px,
        ),
        f_px,
    )
    fasteners.extend(_add_pinion_m2_holes_z(
        cmds, f_px, prefix="P2_PX", body=b_px, cx=SX_X, cy=SX_Y, z_bot=65.3, z_top=71.5, cb_from_top=False,
    ))
    cmds.append(SC.assign_appearance(bodies=[b_px], color=SC.COLOR_TEAL_CYAN))
    cmds.append(SC.group_timeline("P2 XY PinionX Herringbone", features=f_px))
    gear_meta[b_px] = {
        "center_xyz": [SX_X, SX_Y, 68.4], "axis": [0, 0, 1], "teeth": 32, "module_mm": 1.0,
        "helix_deg": -HELIX_DEG, "z_span": [65.3, 71.5], "flat_horn_face_z": 71.5,
    }

    if strip_refs:
        cmds.append(SC.remove_bodies(
            ["Upper_Y_Knob", "Lower_X_Knob", "XL430_W250_T", "XL430_W250_T (2)"],
        ))

    return cmds, {"gears": gear_meta, "fasteners": fasteners}


def build_focus_herringbone_commands(*, strip_refs: bool = True) -> Tuple[List[SC.Cmd], Dict[str, Any]]:
    """Build `cad/parts/02_focus_herringbone_gears.sc` (2 closed watertight herringbone gears)."""
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="02_Focus_Herringbone_Gears"),
        SC.add_param("focus_gear_module", "1.25 mm", comment="Focus herringbone gear module"),
        SC.add_param("focus_motor_teeth", "24", unit="", comment="Focus pinion teeth"),
        SC.add_param("focus_knob_teeth", "36", unit="", comment="Focus knob gear teeth"),
        SC.add_param("gear_face_width", f"{GEAR_W_FOCUS} mm", comment="Focus herringbone gear face width"),
        SC.add_param("helix_angle_deg", "25", unit="", comment="Herringbone helix angle (deg)"),
        SC.add_param("gear_backlash", "0.18 mm", comment="0.4 mm FDM tooth backlash"),
        SC.add_param("print_clearance", "0.25 mm", comment="0.4 mm FDM slip clearance"),
        SC.add_param("m3_hole_dia", "3.4 mm", comment="M3 clearance hole diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="Direct-tap M3 hole diameter"),
        # Tier-0 static context inserts (stripped cleanly via solid.remove at end!)
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Ref_Focus_Knobs"),
        SC.insert_design(
            SC.PARTS_DIR / "00_xl430_w250_t.sc",
            name="Ref_XL430_Focus",
            matrix=[0, 0, -1, SF_X0, 1, 0, 0, SF_Y, 0, -1, 0, SF_Z],
        ),
        SC.activate_component("root"),
    ]
    fasteners: List[Dict[str, Any]] = []
    gear_meta: Dict[str, Any] = {}

    def _collect(c_list: List[SC.Cmd], flist: List[str]) -> None:
        cmds.extend(c_list)
        for c in c_list:
            nm = c.get("params", {}).get("name")
            if nm and c["command"] in ("sketch.create", "solid.extrude", "solid.loft", "solid.fillet", "solid.chamfer"):
                flist.append(nm)

    # ==========================================================================
    # 1. P2_Focus_KnobGear (36T @ m=1.25, beta=+25 deg, X=[-74.8, -66.8] + collar X=[-66.8, -46.0])
    # ==========================================================================
    b_fk = "P2_Focus_KnobGear"
    f_fk: List[str] = []
    # In +X plane (u=+Y, v=+Z), line of centers from Focus_KnobGear (90.5, 98.0) to Focus_Pinion (90.5, 135.5) is +Z (+90 deg).
    # Put tooth at +90.0 deg, hand=+1!
    _collect(
        SC.build_herringbone_gear_cmds(
            "P2_FKG",
            module_mm=1.25, teeth=36, face_width_mm=GEAR_W_FOCUS, helix_angle_deg=HELIX_DEG,
            hand=+1, backlash_mm=BACKLASH,
            center=(-74.8, FOCUS_Y, FOCUS_Z), axis="+X", rotation_deg=90.0,
            operation="new", body_name=b_fk,
        ),
        f_fk,
    )
    # Outboard solid drive hub + split-collar sleeve + 45-deg structural conical root flare into gear face!
    _collect([
        SC.cmd("sketch.create", plane=_yz(-67.2, FOCUS_Y, FOCUS_Z), name="P2_FKG_Sleeve_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="29.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="21.2 mm", direction="positive", operation="join", targets=[b_fk], name="P2_FKG_Sleeve_Ext"),
        SC.cmd("sketch.create", plane=_yz(-67.0, FOCUS_Y, FOCUS_Z), name="P2_FKG_Flare0_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="35.6 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("sketch.create", plane=_yz(-63.8, FOCUS_Y, FOCUS_Z), name="P2_FKG_Flare1_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="29.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.loft", sections=[{"sketch": "P2_FKG_Flare0_Sk"}, {"sketch": "P2_FKG_Flare1_Sk"}],
               operation="join", targets=[b_fk], name="P2_FKG_RootFlare_Loft"),
    ], f_fk)

    # Integrated direct-tap M3 pinch lug on -Z bottom side at X=[-60.5, -51.5] (9.0 mm wide in X -> 3.1 mm axial walls!)
    # Screw axis along -Y (head on -Y front side -> wide-open 150+ mm operator hex-driver access from front!)
    # In YZ plane (u=Y, v=Z relative to (90.5, 98.0)):
    #   v_bolt = -16.50, v_out = -20.20 (2.30 mm walls), u_clr = [-7.50, -0.75], u_tap = [+0.75, +8.75] (8.00 mm thread!)
    #   R_driver_clear = 4.35 mm >> 3.35 mm probe! R_swept = 21.41 mm!
    u_clr_end = -7.50
    u_tap_end = 8.75
    v_bolt = -16.50
    v_out = -20.20
    v_in = -9.50  # hypot(8.75, 9.50) = 12.91 < 14.60 -> cleanly inside OD 29.2 sleeve
    lug_yz_pts = [
        [u_clr_end, v_out],
        [u_tap_end, v_out],
        [u_tap_end, v_in],
        [u_clr_end, v_in],
    ]
    _collect([
        SC.cmd("sketch.create", plane=_yz(-60.5, FOCUS_Y, FOCUS_Z), name="P2_FKG_Lug_Sk"),
        *SC.rounded_polygon_cmds(lug_yz_pts, radii=[2.0, 2.0, 0.0, 0.0], constrain=False),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="9.0 mm", direction="positive", operation="join", targets=[b_fk], name="P2_FKG_Lug_Ext"),
    ], f_fk)

    # Cut 1.5 mm split slot strictly across clamping collar X=[-60.5, -45.5] (leaves solid hub X=[-66.8, -60.5] & gear unbroken!)
    _collect([
        SC.cmd("sketch.create", plane=_yz(-60.5, FOCUS_Y, FOCUS_Z), name="P2_FKG_Slot_Sk"),
        SC.cmd("sketch.rectangle.two_point", p0=[-0.75, v_out - 1.5], p1=[0.75, 0.0]),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="15.2 mm", direction="positive", operation="cut", targets=[b_fk], name="P2_FKG_Slot_Cut"),
    ], f_fk)

    # M3 direct-tap (Ø2.8 mm) in +Y rear ear & M3 clearance (Ø3.4 mm) in -Y front ear at X=-56.0, Z=98.0-16.50=81.50
    x_bolt = -56.0
    z_bolt = FOCUS_Z + v_bolt
    _collect([
        # Tap ear: plane at Y = 90.5 + 0.50, normal=-Y -> direction='negative' extrudes +Y through +8.75!
        SC.cmd("sketch.create", plane=_xz(FOCUS_Y + 0.50, x_bolt, z_bolt), name="P2_FKG_M3Tap_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="m3_tap_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{u_tap_end + 0.5:.3f} mm", direction="negative", operation="cut", targets=[b_fk], name="P2_FKG_M3Tap_Cut"),
        # Clearance ear: plane at Y = 90.5 - 0.50, normal=-Y -> direction='positive' extrudes -Y through -7.50!
        SC.cmd("sketch.create", plane=_xz(FOCUS_Y - 0.50, x_bolt, z_bolt), name="P2_FKG_M3Clr_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="m3_hole_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{abs(u_clr_end) + 0.5:.3f} mm", direction="positive", operation="cut", targets=[b_fk], name="P2_FKG_M3Clr_Cut"),
    ], f_fk)

    # Conformal tapered bore gripping Left Fine_Focus_Knob (X=-60.8: Ø22.86 -> X=-45.5: Ø24.75, +0.15 mm radial clear!)
    _collect([
        SC.cmd("sketch.create", plane=_yz(-60.8, FOCUS_Y, FOCUS_Z), name="P2_FKG_BoreL_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="22.86 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("sketch.create", plane=_yz(-45.5, FOCUS_Y, FOCUS_Z), name="P2_FKG_BoreR_Sk"),
        SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.75 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.loft", sections=[{"sketch": "P2_FKG_BoreL_Sk"}, {"sketch": "P2_FKG_BoreR_Sk"}],
               operation="cut", targets=[b_fk], name="P2_FKG_TaperBore_Cut"),
    ], f_fk)

    cmds.append(SC.assign_appearance(bodies=[b_fk], color=SC.COLOR_AMBER_ORANGE))
    cmds.append(SC.group_timeline("P2 Focus KnobGear Herringbone", features=f_fk))

    r_swept_fk = math.hypot(max(abs(u_tap_end), abs(u_clr_end)) - 2.0, abs(v_out) - 2.0) + 2.0
    u_probe0 = abs(u_clr_end) + 0.6
    r_drv_fk = abs(v_bolt) - math.sqrt(max(0.0, 14.6 ** 2 - u_probe0 ** 2))
    fasteners.append({
        "name": "P2_FKG_Pinch_M3",
        "origin_xyz": [round(x_bolt, 3), round(FOCUS_Y + u_clr_end, 3), round(z_bolt, 3)],
        "axis_dir": [0.0, -1.0, 0.0],
        "head_dia": 5.5,
        "shaft_len": 16.0,
        "driver_reach_mm": 40.0,
        "stage": "on_microscope",
    })
    gear_meta[b_fk] = {
        "center_xyz": [-70.8, FOCUS_Y, FOCUS_Z], "axis": [1, 0, 0], "teeth": 36, "module_mm": 1.25,
        "helix_deg": +HELIX_DEG, "x_span": [-74.8, -46.0], "r_swept_lug_mm": round(r_swept_fk, 2),
        "driver_clear_r_mm": round(r_drv_fk, 2), "thread_depth_mm": round(u_tap_end - 0.75, 2),
    }

    # ==========================================================================
    # 2. P2_Focus_Pinion (24T @ m=1.25, beta=-25 deg, X=[-74.8, -66.8], flat +X horn face!)
    # ==========================================================================
    b_fp = "P2_Focus_Pinion"
    f_fp: List[str] = []
    # Valley faces -Z (-90 deg) -> tooth center at -90 + 180/24 = -82.5 deg, hand=-1!
    _collect(
        SC.build_herringbone_gear_cmds(
            "P2_FP",
            module_mm=1.25, teeth=24, face_width_mm=GEAR_W_FOCUS, helix_angle_deg=HELIX_DEG,
            hand=-1, backlash_mm=BACKLASH,
            center=(-74.8, SF_Y, SF_Z), axis="+X", rotation_deg=-90.0 + 180.0 / 24.0,
            bore_dia_mm=None, operation="new", body_name=b_fp,
        ),
        f_fp,
    )
    fasteners.extend(_add_pinion_m2_holes_x(
        cmds, f_fp, prefix="P2_FP", body=b_fp, x_min=-74.8, x_max=-66.8, cy=SF_Y, cz=SF_Z,
    ))
    cmds.append(SC.assign_appearance(bodies=[b_fp], color=SC.COLOR_TEAL_CYAN))
    cmds.append(SC.group_timeline("P2 Focus Pinion Herringbone", features=f_fp))
    gear_meta[b_fp] = {
        "center_xyz": [-70.8, SF_Y, SF_Z], "axis": [1, 0, 0], "teeth": 24, "module_mm": 1.25,
        "helix_deg": -HELIX_DEG, "x_span": [-74.8, -66.8], "flat_horn_face_x": -66.8,
    }

    if strip_refs:
        cmds.append(SC.remove_bodies(
            ["Coarse_Focus_Knobs", "Fine_Focus_Knobs", "XL430_W250_T"],
        ))

    return cmds, {"gears": gear_meta, "fasteners": fasteners}


def _parse_interferences(res: Any) -> List[Dict[str, Any]]:
    steps = res if isinstance(res, list) else res.get("results", [res])
    out: List[Dict[str, Any]] = []
    for s in steps:
        if isinstance(s, dict) and "interferences" in s:
            out.append(s["interferences"])
    return out


def verify_8_angle_mesh_and_knobs(
    xy_fasteners: List[Dict[str, Any]],
    focus_fasteners: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run full B-Rep audit: 8-angle synchronized mesh + Gate 3 driver probes + Gate 4 base-gap sweeps!"""
    report: Dict[str, Any] = {}

    # 1. Verify XY gears + Ref knobs + Ref XL430s static check
    xy_cmds, _ = build_xy_herringbone_commands(strip_refs=False)
    res_xy0 = SC.run_script(xy_cmds + [SC.cmd("inspect.interference")], results=True)
    xy_static_hits = _parse_interferences(res_xy0)[0]

    # 2. 8-angle synchronized rotation of ALL 3 gear pairs with live knobs & servos!
    def _check_pair_8_angles(
        label: str,
        build_pair_cmds_fn,
        p_origin: Sequence[float],
        g_origin: Sequence[float],
        axis_vec: Sequence[float],
        ratio: float,
    ) -> Dict[str, Any]:
        t_s = time.perf_counter()
        cmds = build_pair_cmds_fn()
        for k in range(8):
            if k > 0:
                d_p = 45.0
                d_g = -45.0 * ratio
                cmds.append(SC.cmd("occurrence.move", occurrence="Pin:1", axis=list(axis_vec), origin=list(p_origin), angle=f"{d_p} deg", space="world", move_grounded=True))
                cmds.append(SC.cmd("occurrence.move", occurrence="Gr:1", axis=list(axis_vec), origin=list(g_origin), angle=f"{d_g} deg", space="world", move_grounded=True))
            cmds.append(SC.cmd("inspect.interference"))
        res = SC.run_script(cmds, results=True)
        all_h = _parse_interferences(res)
        counts = []
        details = []
        for deg_idx, hlist in enumerate(all_h):
            p2_h = [h for h in hlist if "P2_" in str(h.get("a", "")) or "P2_" in str(h.get("b", ""))]
            counts.append(len(p2_h))
            if p2_h:
                details.append({"angle_deg": deg_idx * 45, "hits": p2_h})
        return {"elapsed_s": round(time.perf_counter() - t_s, 2), "counts_8_angles": counts, "max_hits": max(counts, default=0), "details": details}

    def _uy_pair_cmds() -> List[SC.Cmd]:
        c: List[SC.Cmd] = [
            SC.cmd("file.new", name="V_UY"),
            SC.add_param("m3_hole_dia", "3.4 mm"), SC.add_param("m3_tap_dia", "2.8 mm"),
            SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_Knobs"),
            SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_SY", matrix=[1, 0, 0, SY_X, 0, 1, 0, SY_Y, 0, 0, 1, SY_Z0]),
            SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_SX", matrix=[-1, 0, 0, SX_X, 0, 1, 0, SX_Y, 0, 0, -1, SX_Z0]),
            SC.activate_component("root"), SC.new_component("Pin", activate=True),
            *SC.build_herringbone_gear_cmds("P2_PY", module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG, hand=-1, backlash_mm=BACKLASH, center=(SY_X, SY_Y, 110.0), axis="+Z", rotation_deg=90.0, bore_dia_mm=8.2, body_name="P2_XY_PinionY"),
            SC.activate_component("root"), SC.new_component("Gr", activate=True),
            *SC.build_herringbone_gear_cmds("P2_UY", module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG, hand=+1, backlash_mm=BACKLASH, center=(KX, KY, 110.0), axis="+Z", rotation_deg=-90.0 + 180.0 / 32.0, body_name="P2_XY_UpperY_Gear"),
            SC.cmd("sketch.create", plane=_xy(115.8, KX, KY), name="S2"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="29.0 mm"), SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="7.75 mm", direction="positive", operation="join", targets=["P2_XY_UpperY_Gear"]),
        ]
        _add_z_split_collar_lug(c, [], prefix="P2_UY", body="P2_XY_UpperY_Gear", cx=KX, cy=KY, z_lug_bot=116.2, z_lug_top=123.55, r_collar_out=14.5, u_bolt=-16.25, u_out=-19.95, v_tap_end=-8.75, v_clr_end=7.25, slot_z_bot=116.2, slot_z_top=123.55)
        c += [
            SC.cmd("sketch.create", plane=_xy(109.5, KX, KY), name="B0"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="23.03 mm"), SC.cmd("sketch.finish"),
            SC.cmd("sketch.create", plane=_xy(124.05, KX, KY), name="B1"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.80 mm"), SC.cmd("sketch.finish"),
            SC.cmd("solid.loft", sections=[{"sketch": "B0"}, {"sketch": "B1"}], operation="cut", targets=["P2_XY_UpperY_Gear"]),
            SC.activate_component("root"),
        ]
        return c

    def _lx_pair_cmds() -> List[SC.Cmd]:
        c: List[SC.Cmd] = [
            SC.cmd("file.new", name="V_LX"),
            SC.add_param("m3_hole_dia", "3.4 mm"), SC.add_param("m3_tap_dia", "2.8 mm"),
            SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_Knobs"),
            SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_SX", matrix=[-1, 0, 0, SX_X, 0, 1, 0, SX_Y, 0, 0, -1, SX_Z0]),
            SC.activate_component("root"), SC.new_component("Pin", activate=True),
            *SC.build_herringbone_gear_cmds("P2_PX", module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG, hand=-1, backlash_mm=BACKLASH, center=(SX_X, SX_Y, 65.3), axis="+Z", rotation_deg=180.0 + 180.0 / 32.0, bore_dia_mm=8.2, body_name="P2_XY_PinionX"),
            SC.activate_component("root"), SC.new_component("Gr", activate=True),
            *SC.build_herringbone_gear_cmds("P2_LX", module_mm=1.0, teeth=32, face_width_mm=GEAR_W_XY, helix_angle_deg=HELIX_DEG, hand=+1, backlash_mm=BACKLASH, center=(KX, KY, 65.3), axis="+Z", rotation_deg=0.0, body_name="P2_XY_LowerX_Gear"),
            SC.cmd("sketch.create", plane=_xy(71.1, KX, KY), name="S1"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="20.6 mm"), SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="7.7 mm", direction="positive", operation="join", targets=["P2_XY_LowerX_Gear"]),
        ]
        _add_z_split_collar_lug(c, [], prefix="P2_LX", body="P2_XY_LowerX_Gear", cx=KX, cy=KY, z_lug_bot=71.5, z_lug_top=78.8, r_collar_out=10.3, u_bolt=-11.95, u_out=-15.65, v_tap_end=-8.50, v_clr_end=7.25, slot_z_bot=71.5, slot_z_top=78.8)
        c += [
            SC.cmd("sketch.create", plane=_xy(64.8, KX, KY), name="B0"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="14.35 mm"), SC.cmd("sketch.finish"),
            SC.cmd("sketch.create", plane=_xy(79.3, KX, KY), name="B1"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="15.82 mm"), SC.cmd("sketch.finish"),
            SC.cmd("solid.loft", sections=[{"sketch": "B0"}, {"sketch": "B1"}], operation="cut", targets=["P2_XY_LowerX_Gear"]),
            SC.activate_component("root"),
        ]
        return c

    def _focus_pair_cmds() -> List[SC.Cmd]:
        c: List[SC.Cmd] = [
            SC.cmd("file.new", name="V_F"),
            SC.add_param("m3_hole_dia", "3.4 mm"), SC.add_param("m3_tap_dia", "2.8 mm"),
            SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Ref_FKnobs"),
            SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_SF", matrix=[0, 0, -1, SF_X0, 1, 0, 0, SF_Y, 0, -1, 0, SF_Z]),
            SC.activate_component("root"), SC.new_component("Pin", activate=True),
            *SC.build_herringbone_gear_cmds("P2_FP", module_mm=1.25, teeth=24, face_width_mm=GEAR_W_FOCUS, helix_angle_deg=HELIX_DEG, hand=-1, backlash_mm=BACKLASH, center=(-74.8, SF_Y, SF_Z), axis="+X", rotation_deg=-90.0 + 180.0 / 24.0, bore_dia_mm=8.2, body_name="P2_Focus_Pinion"),
            SC.activate_component("root"), SC.new_component("Gr", activate=True),
            *SC.build_herringbone_gear_cmds("P2_FKG", module_mm=1.25, teeth=36, face_width_mm=GEAR_W_FOCUS, helix_angle_deg=HELIX_DEG, hand=+1, backlash_mm=BACKLASH, center=(-74.8, FOCUS_Y, FOCUS_Z), axis="+X", rotation_deg=90.0, body_name="P2_Focus_KnobGear"),
            SC.cmd("sketch.create", plane=_yz(-67.2, FOCUS_Y, FOCUS_Z), name="S1"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="29.2 mm"), SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="21.2 mm", direction="positive", operation="join", targets=["P2_Focus_KnobGear"]),
            SC.cmd("sketch.create", plane=_yz(-60.5, FOCUS_Y, FOCUS_Z), name="L1"),
            *SC.rounded_polygon_cmds([[-7.50, -20.20], [8.75, -20.20], [8.75, -9.50], [-7.50, -9.50]], radii=[2.0, 2.0, 0.0, 0.0], constrain=False),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="9.0 mm", direction="positive", operation="join", targets=["P2_Focus_KnobGear"]),
            SC.cmd("sketch.create", plane=_yz(-60.5, FOCUS_Y, FOCUS_Z), name="SL"),
            SC.cmd("sketch.rectangle.two_point", p0=[-0.75, -21.70], p1=[0.75, 0.0]), SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="15.2 mm", direction="positive", operation="cut", targets=["P2_Focus_KnobGear"]),
            SC.cmd("sketch.create", plane=_yz(-60.8, FOCUS_Y, FOCUS_Z), name="B0"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="22.86 mm"), SC.cmd("sketch.finish"),
            SC.cmd("sketch.create", plane=_yz(-45.5, FOCUS_Y, FOCUS_Z), name="B1"), SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.75 mm"), SC.cmd("sketch.finish"),
            SC.cmd("solid.loft", sections=[{"sketch": "B0"}, {"sketch": "B1"}], operation="cut", targets=["P2_Focus_KnobGear"]),
            SC.activate_component("root"),
        ]
        return c

    # 3. Gate 3 EXACT B-Rep hex-driver probe audit (Ø(head_dia + 1.2) x 40 mm @ start_offset=0.6) against own gears + microscope!
    drv_cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="V_DriverProbes"),
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Ref_Frame"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Ref_StageY"),
        SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_XYKnobs"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Ref_FKnobs"),
        SC.insert_design(OUT_XY_SC, name="XY_Gears"),
        SC.insert_design(OUT_FOCUS_SC, name="Focus_Gears"),
        SC.activate_component("root"),
    ]
    probe_names: List[str] = []
    for f in xy_fasteners + focus_fasteners:
        pn = f"Probe_{f['name']}"
        probe_names.append(pn)
        org = f["origin_xyz"]
        ax = f["axis_dir"]
        base = [org[i] + ax[i] * 0.6 for i in range(3)]
        drv_cmds.append(SC.cmd(
            "solid.cylinder",
            diameter=float(f["head_dia"]) + 1.2,
            height=float(f.get("driver_reach_mm", 40.0)),
            base=base,
            axis=ax,
            operation="new_body",
            body_name=pn,
        ))
    drv_cmds.append(SC.cmd("inspect.clearance", bodies=probe_names, clearance=0.0, min_volume=0.01))
    drv_res = SC.run_script(drv_cmds, results=True)
    drv_overlaps = [
        ov for ov in drv_res[-1].get("overlaps", [])
        if not (str(ov.get("a", "")).startswith("Probe_") and str(ov.get("b", "")).startswith("Probe_"))
    ]

    # 4. Gate 4 EXACT base-gap assembly path sweep (+4.5 mm stage raise, dz=-61.9/-17.0 -> dx=+55.0)
    def _check_gap_sweep(gear_body: str, dz_drop: float, ignore_bodies: List[str]) -> Dict[str, Any]:
        c: List[SC.Cmd] = [
            SC.cmd("file.new", name=f"V_Gap_{gear_body}"),
            SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Ref_Frame"),
            SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_XYKnobs", matrix=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 4.5]),
            SC.insert_design(OUT_XY_SC, name="XY_Gears", matrix=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 4.5]),
            SC.activate_component("root"),
        ]
        # Drop straight down in 4 steps, then slide out +X 55 mm in 3 steps!
        hits_all: List[Dict[str, Any]] = []
        n_z = 4
        step_z = dz_drop / n_z
        for i in range(1, n_z + 1):
            c.append(SC.cmd("occurrence.move", occurrence="XY_Gears:1", translate=[0.0, 0.0, -step_z], space="world", move_grounded=True))
            c.append(SC.cmd("inspect.clearance", bodies=[gear_body], clearance=0.0, min_volume=0.01))
        n_x = 3
        step_x = 55.0 / n_x
        for i in range(1, n_x + 1):
            c.append(SC.cmd("occurrence.move", occurrence="XY_Gears:1", translate=[step_x, 0.0, 0.0], space="world", move_grounded=True))
            c.append(SC.cmd("inspect.clearance", bodies=[gear_body], clearance=0.0, min_volume=0.01))
        r = SC.run_script(c, results=True)
        step_idx = 0
        for item in r:
            if isinstance(item, dict) and "overlaps" in item:
                step_idx += 1
                ovs = [
                    ov for ov in item["overlaps"]
                    if ov.get("a") not in ignore_bodies and ov.get("b") not in ignore_bodies
                ]
                if ovs:
                    hits_all.append({"step": step_idx, "overlaps": ovs})
        return {"passed": len(hits_all) == 0, "steps_checked": step_idx, "hits": hits_all}

    report["xy_static_with_refs"] = len([h for h in xy_static_hits if "P2_" in str(h.get("a", "")) or "P2_" in str(h.get("b", ""))])
    report["xy_uppery_8_angles"] = _check_pair_8_angles("XY_UpperY", _uy_pair_cmds, (SY_X, SY_Y, 113.1), (KX, KY, 113.1), (0, 0, 1), 1.0)
    report["xy_lowerx_8_angles"] = _check_pair_8_angles("XY_LowerX", _lx_pair_cmds, (SX_X, SX_Y, 68.4), (KX, KY, 68.4), (0, 0, 1), 1.0)
    report["focus_8_angles"] = _check_pair_8_angles("Focus", _focus_pair_cmds, (-70.8, SF_Y, SF_Z), (-70.8, FOCUS_Y, FOCUS_Z), (1, 0, 0), 24.0 / 36.0)
    report["gate3_driver_probes"] = {"probes_checked": len(probe_names), "passed": len(drv_overlaps) == 0, "overlaps": drv_overlaps}
    report["gate4_base_gap_uppery"] = _check_gap_sweep("P2_XY_UpperY_Gear", 61.9, ["P2_XY_LowerX_Gear", "P2_XY_PinionY", "P2_XY_PinionX"])
    report["gate4_base_gap_lowerx"] = _check_gap_sweep("P2_XY_LowerX_Gear", 17.0, ["P2_XY_UpperY_Gear", "P2_XY_PinionY", "P2_XY_PinionX"])
    return report


def main() -> int:
    t0 = time.perf_counter()
    print(f"Building {OUT_XY_SC}...")
    xy_cmds, xy_meta = build_xy_herringbone_commands(strip_refs=True)
    SC.run_script(xy_cmds, save_file=OUT_XY_SC)
    t_xy = time.perf_counter() - t0
    xy_eval = SC.eval_design(OUT_XY_SC)
    xy_bodies = [b["name"] for b in xy_eval.get("bodies", [])]
    print(f"  XY built in {t_xy:.2f}s | bodies ({len(xy_bodies)}): {xy_bodies} | errors: {xy_eval.get('errors', [])}")

    t1 = time.perf_counter()
    print(f"Building {OUT_FOCUS_SC}...")
    f_cmds, f_meta = build_focus_herringbone_commands(strip_refs=True)
    SC.run_script(f_cmds, save_file=OUT_FOCUS_SC)
    t_f = time.perf_counter() - t1
    f_eval = SC.eval_design(OUT_FOCUS_SC)
    f_bodies = [b["name"] for b in f_eval.get("bodies", [])]
    print(f"  Focus built in {t_f:.2f}s | bodies ({len(f_bodies)}): {f_bodies} | errors: {f_eval.get('errors', [])}")

    print("Running 8-angle B-Rep mesh + Gate 3 driver probes + Gate 4 base-gap sweep audit...")
    ver = verify_8_angle_mesh_and_knobs(xy_meta["fasteners"], f_meta["fasteners"])
    print("  Verification:", json.dumps(ver, indent=2))

    meta = {
        "xy_part_file": str(OUT_XY_SC.relative_to(SC.REPO_ROOT)).replace("\\", "/"),
        "focus_part_file": str(OUT_FOCUS_SC.relative_to(SC.REPO_ROOT)).replace("\\", "/"),
        "xy_bodies": xy_bodies,
        "focus_bodies": f_bodies,
        "build_timings_s": {"xy_4_gears_s": round(t_xy, 2), "focus_2_gears_s": round(t_f, 2)},
        "xy_gears": xy_meta["gears"],
        "focus_gears": f_meta["gears"],
        "xy_fasteners": xy_meta["fasteners"],
        "focus_fasteners": f_meta["fasteners"],
        "verification": ver,
    }
    META_OUT.parent.mkdir(parents=True, exist_ok=True)
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {META_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
