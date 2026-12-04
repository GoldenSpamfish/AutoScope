"""Phase 2 (Variant A — Compact 360-deg Upper-Spine Wrap & Box-Truss Saddle): `cad/parts/01_var_a_focus.sc`.

Strict `solidcraft-bottom-up/SKILL.md` workflow:
  1. `component.insert_design` of sibling Tier-0 parts in `cad/parts/` (`00_microscope_frame.sc`,
     `00_focus_knobs.sc`, `00_xl430_w250_t.sc`) with `Ref_` prefix and ZERO `../` paths.
  2. Model 4 smooth sculpted `Fridge_Bracket`-aesthetic printable parts (24T:36T @ m=1.25 mm, C=37.5 mm):
     - `VarA_Focus_Bracket_Left` (Matte Slate-Blue):
         * TRUE 360-deg closed upper-spine collar (left half, Z=[155.25, 183.0]) wrapping front,
           left, AND rear faces of the live 34 x 38.5 mm upper spine (clean arched scallop clearing
           the Z-stop thumbscrew at (0, 70, 155..171.55)!).
         * 3x deep direct-tap M3 bosses (`m3_tap_dia = 2.8 mm`, 13 mm depth — 1 front + 2 rear,
           zero captive hex nuts!) -> physically impossible to pry open or rock!
         * Dual sculpted cheek stabilizer legs hugging the left 42 mm lower neck (Z=[124, 155.25])
           while leaving XL430 rear idler & JST bay (Y=[73, 108]) 100% open!
         * Smooth rounded-polygon Front & Rear Side Cheeks with `Fridge_Bracket`-style recessed
           triangular truss pockets (`R3.5` corners, `R1.5` floor fillets, `0.7 mm` rim chamfers),
           sculpted top monocoque arch roof with recessed weight pocket, rounded-perimeter 3.3 mm
           servo plate with parametric `focus_center_dist` horn & recessed ±2.5 mm M2.5 backlash
           slots, and continuous `R3.0` structural / `R2.0` ergonomic perimeter fillets!
     - `VarA_Focus_Collar_Right` (Matte Slate-Blue):
         * TRUE 360-deg upper-spine collar (right half, Z=[155.25, 183.0]) with sculpted stepped
           clamping ears (1 front + 2 rear counterbored `m3_hole_dia = 3.3 mm` bolts entering
           cleanly from +X with wide-open Gate 3 hex-driver access!), recessed side truss pocket,
           and smooth filleted snap-in Rear TTL daisy-chain cable clip tucked between rear bolts!
     - `VarA_Focus_Knob_Gear` (Amber-Orange):
         * Parametric `focus_knob_teeth` (36T @ 1.25 mm) ISO 53 unbroken gear + 3.7-deg tapered
           split pinch-collar matching `00_focus_knobs.sc` + compact rounded direct-tap M3 ear
           (`X=[-61.0, -46.2]`, `R_swept <= 23.3 mm` -> +2.9 mm clear of XL430 & +0.5 mm clear
           of front plate across full 360-deg rotation!) + 45-deg support-free ramp + fillets!
     - `VarA_Focus_Motor_Pinion` (Teal-Cyan):
         * Parametric `focus_motor_teeth` (24T @ 1.25 mm) flat horn pinion (`X=[-73.4, -65.4]`),
           tooth-in-valley phased for every tooth count, Ø8.5 horn bore, 4x counterbored M2 on Ø16 PCD.
  3. Final feature: `solid.remove` strips ALL `Ref_*` bodies so `cad/parts/01_var_a_focus.sc` exports
     ONLY the 4 clean `VarA_Focus_*` solid bodies with ZERO leaked reference bodies!

Also writes `scans/analysis/var_a_focus_manifest.json` formatted directly for `scripts/sc_verify_design.py`.

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_var_a_focus
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import scripts.sc_helpers as SC

OUT_SC = SC.PARTS_DIR / "01_var_a_focus.sc"
MANIFEST_OUT = SC.REPO_ROOT / "scans" / "analysis" / "var_a_focus_manifest.json"
SHOT_DIR = Path(r"C:\Users\Fish\.gemini\antigravity\brain\7367a685-5476-4dcc-97d4-f5c587914017\scratch\var_a_focus")

# Shared world coordinates (matching 00_microscope_frame.sc & 00_focus_knobs.sc)
AXIS_Y = 90.5
AXIS_Z = 98.0
X_CASE_FRONT = -61.50
X_PLATE_OUT = -64.80
X_HORN_FACE = X_CASE_FRONT - 3.90   # -65.40 mm (+0.60 mm clear of mounting plate!)
X_SERVO_CENTER = X_CASE_FRONT + 17.00  # -44.50 mm


def focus_servo_matrix(center_dist_expr: SC.Coord = "98 mm + focus_center_dist") -> List[SC.Coord]:
    """XL430-W250-T world matrix: horn -X at X=-65.40, +11.25 short edge -Z (+3.10 mm above coarse knob)."""
    return [0, 0, -1, X_SERVO_CENTER, 1, 0, 0, AXIS_Y, 0, -1, 0, center_dist_expr]


def _xy(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    """Sketch (u,v)=(+X,+Z), normal=-Y (direction='negative' extrudes +Y)."""
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _xz_pos_y(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    """Sketch (u,v)=(-X,+Z), normal=+Y (direction='negative' extrudes -Y into body from +Y outer face)."""
    return {"origin": [ox, oy, oz], "x_dir": [-1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    """Sketch (u,v)=(+Y,+Z), normal=+X (direction='negative' extrudes -X)."""
    return {"origin": [ox, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _pbr_3dprint() -> Dict[str, float]:
    return {"metallic": 0.0, "roughness": 0.42, "dielectric_ior": 1.49}


def _named_gear(name: str, *, pattern_name: str, **kwargs: Any) -> Tuple[List[SC.Cmd], List[str]]:
    gcmds = SC.build_spur_gear_cmds(name, **kwargs)
    fnames: List[str] = []
    for c in gcmds:
        if c["command"] in ("sketch.create", "solid.extrude"):
            nm = c["params"].get("name")
            if nm:
                fnames.append(nm)
        elif c["command"] == "solid.pattern.circular":
            fnames.append(pattern_name)
    return gcmds, fnames


def build_var_a_focus_commands(
    *,
    strip_refs: bool = True,
    ref_body_names: Sequence[str] = (
        "Microscope_Frame",
        "Microscope_ZCarrier_Optics",
        "Coarse_Focus_Knobs",
        "Fine_Focus_Knobs",
        "XL430_W250_T",
    ),
) -> List[SC.Cmd]:
    """Build Variant A Focus Mod commands (100% bottom-up Tier-1 part file)."""
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="01_VarA_Focus"),
        # Disciplined shared/variant-driving parameters ONLY (direct clickable numbers on one-off features!)
        SC.add_param("focus_gear_module", "1.25 mm", comment="Variant A Focus spur gear module"),
        SC.add_param("focus_motor_teeth", "24", unit="", comment="Variant A Focus XL430 motor pinion teeth"),
        SC.add_param("focus_knob_teeth", "36", unit="", comment="Variant A Focus fine-knob clamp gear teeth"),
        SC.add_param(
            "focus_center_dist",
            "(focus_motor_teeth + focus_knob_teeth) * focus_gear_module / 2",
            comment="37.50 mm default (24:36 @ 1.25 mm)",
        ),
        SC.add_param("gear_face_width", "8 mm", comment="3D-printed spur gear face width"),
        SC.add_param("gear_backlash", "0.18 mm", comment="0.4 mm FDM tooth backlash"),
        SC.add_param("print_clearance", "0.25 mm", comment="0.4 mm FDM slip clearance"),
        SC.add_param("m3_hole_dia", "3.3 mm", comment="M3 clearance hole diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="Direct thread-into-plastic M3 tap hole diameter"),
        # Tier-0 static context inserts (same folder cad/parts/ -> ZERO ../)
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Ref_Frame"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Ref_Focus_Knobs"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_Focus_Servo", matrix=focus_servo_matrix()),
        SC.activate_component("root"),
    ]

    # Parametric coordinates
    x_cl_in = "-21 mm - print_clearance"            # -21.25 mm (left lower neck)
    x_cl_out = "-21 mm - print_clearance - 5.5 mm"  # -26.75 mm (+0.75 clear of XL430 -27.50!)
    x_sp_l = "-17 mm - print_clearance"             # -17.25 mm (left upper spine)
    x_sp_r = "17 mm + print_clearance"              # +17.25 mm (right upper spine)
    x_cr_out = "17 mm + print_clearance + 6.75 mm"  # +24.00 mm (right collar outer wall)
    y_sp_f = "77.35 mm - print_clearance"           # 77.10 mm (front upper spine face)
    y_sp_r = "115.85 mm + print_clearance"          # 116.10 mm (rear upper spine face)
    y_nk_r = "113 mm + print_clearance"             # 113.25 mm (lower neck rear face)
    z_sh = "155 mm + print_clearance"               # 155.25 mm (horizontal neck shoulder seat)
    z_servo = "98 mm + focus_center_dist"           # 135.50 mm (XL430 shaft Z)
    z_plate_bot = "98 mm + focus_center_dist - 15 mm"   # 120.50 mm (+5.25 above fine knob!)
    z_plate_top = "98 mm + focus_center_dist + 45 mm"   # 180.50 mm
    z_roof_bot = "98 mm + focus_center_dist + 39 mm"    # 174.50 mm (+3.75 above XL430 top 170.75!)

    f_left: List[str] = []
    f_right: List[str] = []
    f_kgear: List[str] = []
    f_pin: List[str] = []

    def _add(c_list: List[SC.Cmd], folder: List[str]) -> None:
        for c in c_list:
            cmds.append(c)
            if c["command"] in ("sketch.create", "solid.extrude", "solid.revolve", "solid.fillet", "solid.chamfer"):
                nm = c["params"].get("name")
                if nm:
                    folder.append(nm)

    # ==========================================================================
    # BODY 1: VarA_Focus_Bracket_Left (360-deg Upper-Spine Collar Left + Sculpted Truss Servo Cradle)
    # ==========================================================================
    b_left = "VarA_Focus_Bracket_Left"

    # 1a. Left Upper-Spine Side & Rear Wrap (Z = [155.25, 183.0], height 27.75 mm)
    #     Wraps left spine (-17.25), sits on Z=155.25 neck shoulder out to -26.75, wraps rear (116.1..131.5) to X=-1.0!
    #     Front edge at Y=70.2 mm (+0.70 mm clear of Stage_Y_Table at full dY=+15 mm -> Y_max=69.50!)
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, z_sh), name="VA_Left_UpperRearWrap_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [x_cl_out, "70.2 mm"],    # 0: flush front face (+0.70 mm clear of Stage_Y_Table at dY=+15!)
                ["-7 mm",  "70.2 mm"],    # 1: stops clear of Ø7.5 Z-stop at X=[-3.75,+3.75] (Z<173)!
                ["-7 mm",  y_sp_f],       # 2: inner front face of upper spine (77.10)
                [x_sp_l,   y_sp_f],       # 3: front-left spine corner (-17.25, 77.10)
                [x_sp_l,   y_sp_r],       # 4: rear-left spine corner (-17.25, 116.10)
                ["-1 mm",  y_sp_r],       # 5: 2 mm rear clamp gap (-1..+1)
                ["-1 mm",  "131.5 mm"],   # 6: 15.4 mm thick rear direct-tap boss outer
                [x_cl_out, "131.5 mm"],   # 7: rear-left outer corner
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="183 mm - 155 mm - print_clearance",  # Z = [155.25, 183.0]
            operation="new",
            name="VA_Left_UpperRearWrap_Ext",
            body_name=b_left,
        ),
    ], f_left)

    # 1b. Front Upper-Spine Bridge Above Z-Stop (Z = [173.0, 183.0], X = [-20.0, -1.0], Y = [63.5, 77.10])
    #     Completes TRUE 360-deg front clamp ear right above Z-stop thumbscrew (Z_max=171.55 -> +1.45 mm clear!)
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, 173.0), name="VA_Left_FrontBridge_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["-20 mm", "63.5 mm"],
                ["-1 mm",  "63.5 mm"],
                ["-1 mm",  y_sp_f],
                ["-20 mm", y_sp_f],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="10 mm",  # Z = [173.0, 183.0]
            operation="join",
            targets=[b_left],
            name="VA_Left_FrontBridge_Ext",
        ),
    ], f_left)

    # 1c. Dual Lower-Neck Cheek Stabilizer Legs (Z = [124.0, 155.25], X = [-26.75, -21.25])
    #     Front leg Y=[70.2, 74.8] (+0.70 clear of Stage dY=+15!) & Rear leg Y=[108.0, 116.1]
    #     Keeps entire XL430 rear & idler bay (Y=[74.8, 108.0]) 100% OPEN!
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, 124.0), name="VA_Left_LowerLegs_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [x_cl_out, "70.2 mm"],
                [x_cl_in,  "70.2 mm"],
                [x_cl_in,  "74.8 mm"],
                [x_cl_out, "74.8 mm"],
            ],
            closed=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [x_cl_out, "108 mm"],
                [x_cl_in,  "108 mm"],
                [x_cl_in,  y_nk_r],
                [x_sp_l,   y_nk_r],
                [x_sp_l,   y_sp_r],
                [x_cl_out, y_sp_r],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="31.5 mm",  # Z = [124.0, 155.5] cleanly penetrates upper collar!
            operation="join",
            targets=[b_left],
            name="VA_Left_LowerLegs_Ext",
        ),
    ], f_left)

    # 1d. Sculpted G1-Smooth S-Curve Front & Rear Side Cheeks (`Fridge_Bracket` R12 tangent curves!)
    #     Front cheek Y=[70.2, 74.8] (4.6 mm thick: +0.70 clear of Stage dY=+15, +1.45 clear of XL430!)
    #     Rear cheek Y=[108.0, 114.0] (6.0 mm thick: +3.25 clear of XL430!)
    cheek_pts = [
        [X_PLATE_OUT, 120.5],
        [-56.0,       120.5],
        [-32.0,       124.0],
        [-21.25,      124.0],
        [-21.25,      183.0],
        [-28.0,       183.0],
        [-40.0,       180.5],
        [X_PLATE_OUT, 180.5],
    ]
    cheek_radii = [0.0, 12.0, 12.0, 0.0, 0.0, 12.0, 12.0, 0.0]
    for tag, y0, thick in [("FrontCheek", 70.2, "4.6 mm"), ("RearCheek", 108.0, "6 mm")]:
        _add([
            SC.cmd("sketch.create", plane=_xz(0.0, y0, 0.0), name=f"VA_Left_{tag}_Sk"),
            *SC.rounded_polygon_cmds(cheek_pts, radii=cheek_radii, constrain=True),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=thick,
                direction="negative",  # _xz normal=-Y -> negative extrudes +Y!
                operation="join",
                targets=[b_left],
                name=f"VA_Left_{tag}_Ext",
            ),
        ], f_left)

    # 1e. Sculpted Top Monocoque Roof Stiffener (Z=[174.5, 180.5], X=[-64.8, -44.0], Y=[70.2, 114.0])
    #     Locks both cheeks + front plate into rigid box girder; leaves rear JST cable bay [-44..-17] wide open!
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, z_roof_bot), name="VA_Left_TopRoof_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [f"{X_PLATE_OUT} mm", "70.2 mm"],
                ["-44 mm",            "70.2 mm"],
                ["-44 mm",            "114 mm"],
                [f"{X_PLATE_OUT} mm", "114 mm"],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="6 mm",
            operation="join",
            targets=[b_left],
            name="VA_Left_TopRoof_Ext",
        ),
    ], f_left)

    # 1f. 3.3 mm XL430 Front Mounting Plate (X=[-64.80, -61.50], Y=[70.2, 114.0], Z=[120.5, 180.5])
    _add([
        SC.cmd("sketch.create", plane=_yz(X_CASE_FRONT, 0.0, 0.0), name="VA_Left_FrontPlate_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["70.2 mm", z_plate_bot],
                ["114 mm",  z_plate_bot],
                ["114 mm",  z_plate_top],
                ["70.2 mm", z_plate_top],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="3.3 mm",
            direction="negative",
            operation="join",
            targets=[b_left],
            name="VA_Left_FrontPlate_Ext",
        ),
    ], f_left)

    # 1g. Parametric XL430 Horn Slot (Ø23 ± 2.5 mm) + 4x Recessed M2.5 Backlash Slots (±2.5 mm)
    #     Plane origin sits LIVE on (X, AXIS_Y, 98 mm + focus_center_dist) so ALL slots track focus_center_dist!
    m25_pts = [(-11.0, -8.0), (11.0, -8.0), (-11.0, 32.0), (11.0, 32.0)]
    slot_plane_thru = {"origin": [f"{X_CASE_FRONT + 0.5} mm", f"{AXIS_Y} mm", z_servo], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    slot_cmds = [SC.cmd("sketch.create", plane=slot_plane_thru, name="VA_Left_BacklashSlots_Sk")]
    slot_cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[0.0, -2.5], p1=[0.0, 2.5], width="23 mm"))
    for sy, sz in m25_pts:
        slot_cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sy, sz - 2.5], p1=[sy, sz + 2.5], width="2.8 mm"))
    slot_cmds.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="5.0 mm", direction="negative", operation="cut", targets=[b_left], name="VA_Left_BacklashSlots_Cut"),
    ])
    _add(slot_cmds, f_left)

    # Recessed M2.5 SHCS head counterbore slots (Ø5.2 mm, 1.3 mm deep from X=-64.80 -> +0.60 mm behind gears!)
    slot_plane_cb = {"origin": [f"{X_PLATE_OUT - 0.5} mm", f"{AXIS_Y} mm", z_servo], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    cb_cmds = [SC.cmd("sketch.create", plane=slot_plane_cb, name="VA_Left_M25Cbore_Sk")]
    for sy, sz in m25_pts:
        cb_cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sy, sz - 2.5], p1=[sy, sz + 2.5], width="5.2 mm"))
    cb_cmds.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="1.8 mm", direction="positive", operation="cut", targets=[b_left], name="VA_Left_M25Cbore_Cut"),
    ])
    _add(cb_cmds, f_left)

    # 1h. 3x Deep Direct-Tap M3 Clamping Holes (m3_tap_dia = 2.8 mm, 13.0 mm engagement from X=-1.0 to -14.0!)
    #     1 Front Upper-Spine M3 at (Y=68.3, Z=178.0) + 2 Rear Upper-Spine M3 at (Y=126.2, Z=162.5 & 176.5)
    _add([
        SC.cmd("sketch.create", plane=_yz(-0.5, 0.0, 0.0), name="VA_Left_M3TapHoles_Sk"),
        SC.cmd("sketch.circle.center", center=[68.3, 178.0], diameter="m3_tap_dia"),
        SC.cmd("sketch.circle.center", center=[126.2, 162.5], diameter="m3_tap_dia"),
        SC.cmd("sketch.circle.center", center=[126.2, 176.5], diameter="m3_tap_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="13.5 mm", direction="negative", operation="cut", targets=[b_left], name="VA_Left_M3TapHoles_Cut"),
    ], f_left)

    # 1i. `Fridge_Bracket`-Style Recessed Triangular Truss Pockets on BOTH Side Cheeks & Top Roof!
    #     Front cheek outer face (Y=70.2, normal=-Y -> direction='negative' cuts +Y into 4.6 mm cheek, 2.6 mm backing web!)
    _add(SC.truss_pocket_cmds(
        plane=_xz(0.0, 70.2, 0.0),
        name="VA_Left_FrontTruss",
        pts=[[-57.5, 130.5], [-29.0, 130.5], [-29.0, 173.5], [-57.5, 170.5]],
        depth=2.0,
        target_body=b_left,
        corner_r=4.0,
        floor_r=1.0,
        rim_chamfer=0.6,
        direction="negative",
    ), f_left)
    #     Rear cheek outer face (Y=114.0, normal=+Y via _xz_pos_y -> direction='negative' cuts -Y into 6.0 mm cheek!)
    _add(SC.truss_pocket_cmds(
        plane=_xz_pos_y(0.0, 114.0, 0.0),
        name="VA_Left_RearTruss",
        pts=[[29.0, 130.5], [57.5, 130.5], [57.5, 170.5], [29.0, 173.5]],
        depth=2.8,
        target_body=b_left,
        corner_r=4.0,
        floor_r=1.5,
        rim_chamfer=0.7,
        direction="negative",
    ), f_left)
    #     Top roof recessed weight-relief pocket (Z=180.5, normal=+Z -> direction='negative' cuts -Z into roof!)
    _add(SC.truss_pocket_cmds(
        plane=_xy(0.0, 0.0, 180.5),
        name="VA_Left_RoofPocket",
        pts=[[-60.0, 76.5], [-48.0, 76.5], [-48.0, 106.5], [-60.0, 106.5]],
        depth=2.2,
        target_body=b_left,
        corner_r=3.5,
        floor_r=1.2,
        rim_chamfer=0.6,
        direction="negative",
    ), f_left)

    # 1j. Structural Internal Root Fillets + Generous Continuous Ergonomic Outer Perimeter Fillets!
    _add([
        SC.fillet_edges(
            [
                [-54.0, 108.0, 174.5],   # Rear cheek to top roof internal root (+3.25 clear of XL430 -> R3 clears!)
                [-61.5, 108.0, 150.0],   # Front plate to rear cheek internal vertical root
                [-61.5, 90.5, 174.5],    # Front plate to top roof internal horizontal root
                [-26.75, 114.0, 169.0],  # Rear cheek to rear boss outer junction
            ],
            3.0, body=b_left, tangent_chain=False, fit="reduce", name="VA_Left_StructFillets_R3",
        ),
        SC.fillet_edges(
            [
                [-54.0, 74.8, 174.5],    # Front cheek to top roof internal root (+1.45 clear of XL430 -> R1.2 leaves +0.25!)
                [-61.5, 74.8, 150.0],    # Front plate to front cheek internal vertical root
            ],
            1.2, body=b_left, tangent_chain=False, fit="reduce", name="VA_Left_FrontRootFillets_R1_2",
        ),
        SC.fillet_edges(
            [
                [-54.0, 70.2, 180.5],    # Front cheek G1-smooth top contour (rolls across R12 ramp!)
                [-54.0, 114.0, 180.5],   # Rear cheek G1-smooth top contour (rolls across R12 ramp!)
                [-60.0, 70.2, 120.5],    # Front cheek G1-smooth bottom contour (rolls across R12 under-curve!)
                [-60.0, 114.0, 120.5],   # Rear cheek G1-smooth bottom contour (rolls across R12 + R3 root!)
            ],
            1.6, body=b_left, tangent_chain=True, fit="reduce", name="VA_Left_CheekContours_R1_6",
        ),
        SC.fillet_edges(
            [
                [-64.8, 90.5, 180.5],    # Continuous 360-deg front-plate outer perimeter loop (rolls cleanly around R1.6 corners!)
            ],
            1.2, body=b_left, tangent_chain=True, fit="reduce", name="VA_Left_FrontLoop_R1_2",
        ),
        SC.fillet_edges(
            [
                [-44.0, 90.5, 180.5],    # Top roof rear outer edge
                [-26.75, 131.5, 169.0],  # Rear-left upper collar vertical corner
                [-14.0, 131.5, 183.0],   # Rear collar top outer edge
                [-14.0, 131.5, 155.25],  # Rear collar bottom outer edge
                [-20.0, 63.5, 178.0],    # Front ear left vertical corner (matches Right Collar symmetry!)
                [-10.0, 63.5, 183.0],    # Front bridge ear top outer edge
                [-10.0, 63.5, 173.0],    # Front bridge ear bottom outer edge (over Z-stop!)
            ],
            1.8, body=b_left, tangent_chain=False, fit="reduce", name="VA_Left_CollarEdges_R1_8",
        ),
    ], f_left)
    cmds.append(SC.assign_appearance(bodies=[b_left], color=SC.COLOR_SLATE_BLUE, pbr=_pbr_3dprint()))

    # ==========================================================================
    # BODY 2: VarA_Focus_Collar_Right (360-deg Upper-Spine Collar Right + Open-Access Ears + TTL Clip)
    # ==========================================================================
    b_right = "VarA_Focus_Collar_Right"

    # 2a. Right Upper-Spine Side Wall + 5.9 mm Solid Rear Bridge + Stepped Rear Clamp Ear (Z = [155.25, 183.0])
    #     Front/rear bridges stop at Y=72.2 & Y=122.0 so +X M3 hex-driver probes (Y=68.3 & Y=126.2)
    #     clear the bridges by +0.55..+0.85 mm with 100% open Gate 3 driver access!
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, z_sh), name="VA_Right_CollarMain_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["7 mm",   "72.2 mm"],    # 0: lower front shoulder bridge (4.9 mm thick, clear of Z-stop!)
                [x_cr_out, "72.2 mm"],    # 1: front-right corner (+24.0, 72.2 — +0.55 clear of Y=68.3 driver!)
                [x_cr_out, "122 mm"],     # 2: rear-right corner (+24.0, 122.0 — 5.9 mm rear bridge, +0.85 clear of Y=126.2!)
                ["11.5 mm", "122 mm"],    # 3: step inward to sculpted rear bolt ear (+11.5)
                ["11.5 mm", "131.5 mm"],  # 4: rear bolt ear outer face (+11.5, 131.5)
                ["1 mm",   "131.5 mm"],   # 5: 2 mm rear clamp gap (-1..+1)
                ["1 mm",   y_sp_r],       # 6: inner rear spine contact (+1.0, 116.10)
                [x_sp_r,   y_sp_r],       # 7: rear-right spine corner (+17.25, 116.10)
                [x_sp_r,   y_sp_f],       # 8: front-right spine corner (+17.25, 77.10)
                ["7 mm",   y_sp_f],       # 9: back to Z-stop arch clearance
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="183 mm - 155 mm - print_clearance",  # Z = [155.25, 183.0]
            operation="new",
            name="VA_Right_CollarMain_Ext",
            body_name=b_right,
        ),
    ], f_right)

    # 2b. Front Upper-Spine Clamping Ear Above Z-Stop (Z = [173.0, 183.0], X = [+1.0, +11.5], Y = [63.5, 77.10])
    #     Step cleanly stops at X=+11.5 so +X M3 bolt at (Y=68.3, Z=178.0) has wide-open hex-driver access!
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, 173.0), name="VA_Right_FrontEar_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["1 mm",    "63.5 mm"],
                ["11.5 mm", "63.5 mm"],
                ["11.5 mm", "72.2 mm"],
                ["20 mm",   "72.2 mm"],   # Ties solidly into right spine front bridge!
                ["20 mm",   y_sp_f],
                ["1 mm",    y_sp_f],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="10 mm",
            operation="join",
            targets=[b_right],
            name="VA_Right_FrontEar_Ext",
        ),
    ], f_right)

    # 2c. Smooth Snap-In Rear TTL Daisy-Chain Cable Clip (tucked cleanly at X=[17.5, 24.0], Y=[121.5, 129.5], Z=[166.5, 172.5])
    #     Sits strictly BETWEEN the two rear M3 driver paths (Z=162.5±3.35 & Z=176.5±3.35 -> 0 blocker!)
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, 166.5), name="VA_Right_TTLClip_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["18.0 mm", "121.5 mm"],
                ["24.0 mm", "121.5 mm"],
                ["24.0 mm", "129.8 mm"],
                ["16.5 mm", "129.8 mm"],
                ["16.5 mm", "127.6 mm"],
                ["21.8 mm", "127.6 mm"],
                ["21.8 mm", "124.0 mm"],
                ["18.0 mm", "124.0 mm"],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="6.0 mm",  # Z = [166.5, 172.5]
            operation="join",
            targets=[b_right],
            name="VA_Right_TTLClip_Ext",
        ),
    ], f_right)

    # 2d. 3x M3 Clearance Holes (`m3_hole_dia = 3.3 mm`) + Ø6.2 mm SHCS Counterbores (X=[+9.0, +11.5])
    _add([
        SC.cmd("sketch.create", plane=_yz(0.5, 0.0, 0.0), name="VA_Right_M3Clear_Sk"),
        SC.cmd("sketch.circle.center", center=[68.3, 178.0], diameter="m3_hole_dia"),
        SC.cmd("sketch.circle.center", center=[126.2, 162.5], diameter="m3_hole_dia"),
        SC.cmd("sketch.circle.center", center=[126.2, 176.5], diameter="m3_hole_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="13 mm", direction="positive", operation="cut", targets=[b_right], name="VA_Right_M3Clear_Cut"),
        SC.cmd("sketch.create", plane=_yz(12.0, 0.0, 0.0), name="VA_Right_M3Cbore_Sk"),
        SC.cmd("sketch.circle.center", center=[68.3, 178.0], diameter="6.2 mm"),
        SC.cmd("sketch.circle.center", center=[126.2, 162.5], diameter="6.2 mm"),
        SC.cmd("sketch.circle.center", center=[126.2, 176.5], diameter="6.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="3.0 mm", direction="negative", operation="cut", targets=[b_right], name="VA_Right_M3Cbore_Cut"),
    ], f_right)

    # 2e. Recessed `Fridge_Bracket` Truss Pocket on Right Side Wall (`X = +24.0`)!
    _add(SC.truss_pocket_cmds(
        plane=_yz(24.0, 0.0, 0.0),
        name="VA_Right_SidePocket",
        pts=[[80.0, 160.5], [114.0, 160.5], [114.0, 177.5], [80.0, 177.5]],
        depth=2.5,
        target_body=b_right,
        corner_r=3.5,
        floor_r=1.2,
        rim_chamfer=0.6,
        direction="negative",
    ), f_right)

    # 2f. Structural & Ergonomic Fillets on Right Collar (zero sharp corners!)
    _add([
        SC.fillet_edges(
            [
                [11.5, 122.0, 169.0],    # Rear bolt ear vertical root
                [11.5, 72.2, 178.0],     # Front bolt ear vertical root
            ],
            2.5, body=b_right, tangent_chain=False, fit="reduce", name="VA_Right_StructFillets_R2_5",
        ),
        SC.fillet_edges(
            [
                [24.0, 72.2, 169.0],     # Right outer front vertical edge
                [24.0, 122.0, 160.0],    # Right outer rear vertical edge
                [24.0, 95.0, 183.0],     # Right outer top edge
                [24.0, 95.0, 155.25],    # Right outer bottom edge
                [11.5, 131.5, 169.0],    # Rear ear outer vertical corner
                [6.0, 131.5, 183.0],     # Rear ear top outer edge
                [6.0, 131.5, 155.25],    # Rear ear bottom outer edge
                [11.5, 63.5, 178.0],     # Front ear outer vertical corner
                [6.0, 63.5, 183.0],      # Front ear top outer edge
                [6.0, 63.5, 173.0],      # Front ear bottom outer edge
            ],
            2.0, body=b_right, tangent_chain=False, fit="reduce", name="VA_Right_ErgoFillets_R2",
        ),
        SC.fillet_edges(
            [
                [24.0, 129.8, 169.5],    # TTL clip outer corner
                [20.0, 129.8, 172.5],    # TTL clip top outer edge
                [20.0, 129.8, 166.5],    # TTL clip bottom outer edge
            ],
            1.0, body=b_right, tangent_chain=False, fit="reduce", name="VA_Right_ClipFillets_R1",
        ),
    ], f_right)
    cmds.append(SC.assign_appearance(bodies=[b_right], color=SC.COLOR_SLATE_BLUE, pbr=_pbr_3dprint()))

    # ==========================================================================
    # BODY 3: VarA_Focus_Knob_Gear (36T @ 1.25 + Tapered Split Collar + Compact 360-deg Clear M3 Ear!)
    # ==========================================================================
    b_kgear = "VarA_Focus_Knob_Gear"
    gcmds, gf = _named_gear(
        "VA_KnobGear",
        pattern_name="CircularPattern1",
        module_expr="focus_gear_module",
        teeth_expr="focus_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[f"{X_HORN_FACE} mm", f"{AXIS_Y} mm", f"{AXIS_Z} mm"],
        axis="-X",
        rotation_deg_expr="90",  # Tooth #0 straight UP (+Z) at pitch point!
        bore_dia_expr="14 mm",
        operation="new",
        body_name=b_kgear,
    )
    cmds.extend(gcmds)
    f_kgear.extend(gf)

    # 3b. Native 360-deg Revolve: Solid Hub (-65.40..-60.75) + 3.7-deg Tapered Collar (-60.75..-45.50)
    r_knob_45_5 = 12.25 - 0.5 * math.tan(math.radians(3.7))    # 12.2177 mm at X = -45.50
    r_knob_60_75 = 12.25 - 15.75 * math.tan(math.radians(3.7)) # 11.2313 mm at X = -60.75
    _add([
        SC.cmd("sketch.create", plane=_xz(0.0, AXIS_Y, 0.0), name="VA_KnobGear_Collar_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [f"{X_HORN_FACE - 0.3} mm",     f"{AXIS_Z + 7.0} mm"],
                ["-60.5 mm - print_clearance",  f"{AXIS_Z + 7.0} mm"],
                ["-60.5 mm - print_clearance",  f"{AXIS_Z + r_knob_60_75:.4f} mm + print_clearance"],
                ["-45.5 mm",                    f"{AXIS_Z + r_knob_45_5:.4f} mm + print_clearance"],
                ["-45.5 mm",                    f"{AXIS_Z + 15.6} mm"],
                [f"{X_HORN_FACE - 0.3} mm",     f"{AXIS_Z + 15.6} mm"],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.revolve",
            axis={"origin": [0.0, AXIS_Y, AXIS_Z], "dir": [1.0, 0.0, 0.0]},
            angle="360 deg",
            operation="join",
            targets=[b_kgear],
            name="VA_KnobGear_Collar_Rev",
        ),
    ], f_kgear)

    # 3c. Compact 360-deg-Clear Direct-Tap M3 Pinch Ear on Bottom (-Z)!
    #     Stays strictly X = [-60.8, -46.2] (+0.70 mm axially clear of front plate X=-61.50!)
    #     45-deg support-free ramp from (-60.8, R=15.6) to (-54.8, R=21.6) -> R_swept = 23.3 mm
    #     (+2.95 mm clear below XL430 Z=124.25 at 180-deg rotation!).
    #     Y = [84.0, 100.8]: 5.7 mm clear ear + 1.6 mm split + 9.5 mm solid m3_tap_dia direct-tap ear!
    _add([
        SC.cmd("sketch.create", plane=_xz(0.0, AXIS_Y - 6.5, 0.0), name="VA_KnobGear_PinchEar_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["-60.8 mm", f"{AXIS_Z - 14.2} mm"],
                ["-46.2 mm", f"{AXIS_Z - 14.2} mm"],
                ["-46.2 mm", f"{AXIS_Z - 21.6} mm"],
                ["-54.8 mm", f"{AXIS_Z - 21.6} mm"],
                ["-60.8 mm", f"{AXIS_Z - 15.6} mm"],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="16.8 mm",  # Y = [84.0, 100.8]
            direction="negative",
            operation="join",
            targets=[b_kgear],
            name="VA_KnobGear_PinchEar_Ext",
        ),
        # Axial split relief slot (1.6 mm wide, X=[-45.0, -60.0] -> stops before unbroken 360-deg gear!)
        SC.cmd("sketch.create", plane=_yz(-45.0, 0.0, 0.0), name="VA_KnobGear_SplitSlot_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [f"{AXIS_Y - 0.8} mm", f"{AXIS_Z - 24.0} mm"],
                [f"{AXIS_Y + 0.8} mm", f"{AXIS_Z - 24.0} mm"],
                [f"{AXIS_Y + 0.8} mm", f"{AXIS_Z - 6.0} mm"],
                [f"{AXIS_Y - 0.8} mm", f"{AXIS_Z - 6.0} mm"],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="15 mm", direction="negative", operation="cut", targets=[b_kgear], name="VA_KnobGear_SplitSlot_Cut"),
        # Direct-tap M3 (2.8 mm through both ears) + step-drill front (-Y) ear to m3_hole_dia (3.3 mm)
        SC.cmd("sketch.create", plane=_xz(0.0, AXIS_Y - 7.0, 0.0), name="VA_KnobGear_M3Tap_Sk"),
        SC.cmd("sketch.circle.center", center=[-50.5, AXIS_Z - 18.5], diameter="m3_tap_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="18.0 mm", direction="negative", operation="cut", targets=[b_kgear], name="VA_KnobGear_M3Tap_Cut"),
        SC.cmd("sketch.create", plane=_xz(0.0, AXIS_Y - 7.0, 0.0), name="VA_KnobGear_M3Clear_Sk"),
        SC.cmd("sketch.circle.center", center=[-50.5, AXIS_Z - 18.5], diameter="m3_hole_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="6.8 mm", direction="negative", operation="cut", targets=[b_kgear], name="VA_KnobGear_M3Clear_Cut"),
        # Smooth hub root + rounded pinch-ear fillets (shrinks swept ear corner cleanly!)
        SC.fillet_edges(
            [
                [X_HORN_FACE, AXIS_Y, AXIS_Z + 15.6],
                [-45.5, AXIS_Y, AXIS_Z + 15.6],
            ],
            1.2, body=b_kgear, tangent_chain=True, fit="reduce", name="VA_KnobGear_HubFillets_R1_2",
        ),
        SC.fillet_edges(
            [
                [-50.5, 84.0, AXIS_Z - 21.6],
                [-50.5, 100.8, AXIS_Z - 21.6],
                [-46.2, 86.8, AXIS_Z - 21.6],
                [-46.2, 96.0, AXIS_Z - 21.6],
            ],
            2.0, body=b_kgear, tangent_chain=False, fit="reduce", name="VA_KnobGear_EarFillets_R2",
        ),
    ], f_kgear)
    cmds.append(SC.assign_appearance(bodies=[b_kgear], color=SC.COLOR_AMBER_ORANGE, pbr=_pbr_3dprint()))

    # ==========================================================================
    # BODY 4: VarA_Focus_Motor_Pinion (24T @ 1.25 Flat Direct-Mount XL430 Horn Pinion)
    # ==========================================================================
    b_pin = "VarA_Focus_Motor_Pinion"
    gcmds, gf = _named_gear(
        "VA_Pinion",
        pattern_name="CircularPattern2",
        module_expr="focus_gear_module",
        teeth_expr="focus_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[f"{X_HORN_FACE} mm", f"{AXIS_Y} mm", z_servo],
        axis="-X",
        rotation_deg_expr="270 + 180 / focus_motor_teeth",  # Valley straight DOWN (-Z) for every tooth count!
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=b_pin,
    )
    cmds.extend(gcmds)
    f_pin.extend(gf)

    # 4x M2.0 Horn Mounting Through-Holes (Ø2.3 on Ø16 PCD) + Ø4.4 SHCS Counterbores (2.2 mm deep from outer face)
    pcd = [(8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)]
    p_thru = {"origin": [f"{X_HORN_FACE + 0.5} mm", f"{AXIS_Y} mm", z_servo], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    p_cb = {"origin": [f"{X_HORN_FACE} mm - gear_face_width - 0.5 mm", f"{AXIS_Y} mm", z_servo], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    pin_holes: List[SC.Cmd] = [SC.cmd("sketch.create", plane=p_thru, name="VA_Pinion_M2Holes_Sk")]
    for dy, dz in pcd:
        pin_holes.append(SC.cmd("sketch.circle.center", center=[dy, dz], diameter="2.3 mm"))
    pin_holes.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="gear_face_width + 1 mm", direction="negative", operation="cut", targets=[b_pin], name="VA_Pinion_M2Holes_Cut"),
        SC.cmd("sketch.create", plane=p_cb, name="VA_Pinion_M2Cbore_Sk"),
    ])
    for dy, dz in pcd:
        pin_holes.append(SC.cmd("sketch.circle.center", center=[dy, dz], diameter="4.4 mm"))
    pin_holes.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="2.7 mm", direction="positive", operation="cut", targets=[b_pin], name="VA_Pinion_M2Cbore_Cut"),
    ])
    _add(pin_holes, f_pin)
    cmds.append(SC.assign_appearance(bodies=[b_pin], color=SC.COLOR_TEAL_CYAN, pbr=_pbr_3dprint()))

    # Collapsible timeline folders (4 clean part folders!)
    cmds.extend([
        SC.group_timeline("1. VarA Bracket Left (360° Collar + Truss Cradle)", features=f_left),
        SC.group_timeline("2. VarA Collar Right (360° Clamp + TTL Clip)", features=f_right),
        SC.group_timeline("3. VarA 36T Knob Clamp Gear", features=f_kgear),
        SC.group_timeline("4. VarA 24T Motor Pinion", features=f_pin),
    ])

    # ==========================================================================
    # FINAL FEATURE (strict solidcraft-bottom-up/SKILL.md): Strip ALL Ref_* bodies!
    # ==========================================================================
    cmds.append(SC.activate_component("root"))
    if strip_refs:
        cmds.append(SC.remove_bodies(list(ref_body_names)))

    return cmds


def _snap(sc_path: Path, out_png: Path, cam: Dict[str, Any]) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([
        SC.SC_EXE, "snapshot", str(sc_path), "--out", str(out_png),
        "--width", "1280", "--height", "960", "--camera", json.dumps(cam),
        "--no-grid", "--no-axes", "--quality", "fine",
    ], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"snapshot failed: {r.stderr.strip()}")
    print(f"  [SHOT] {out_png}")


def write_manifest(body_names: Sequence[str]) -> Dict[str, Any]:
    """Write Gate 1-5 verification manifest directly matching `scripts/sc_verify_design.py` schema."""
    servo_mat_num = [0, 0, -1, X_SERVO_CENTER, 1, 0, 0, AXIS_Y, 0, -1, 0, 135.5]
    manifest: Dict[str, Any] = {
        "name": "Variant A Focus — Compact 360° Upper-Spine Wrap (24T:36T @ 1.25mm)",
        "context_inserts": [
            {
                "name": "Ctx_VarA_Focus_XL430",
                "path": "cad/parts/00_xl430_w250_t.sc",
                "matrix": servo_mat_num,
            }
        ],
        "mod_bodies": list(body_names) + ["XL430_W250_T"],
        "printed_bodies": list(body_names),
        "ignore_pairs": [],
        "slew": {
            "stage_x_bodies": ["Stage_X_Carriage"],
            "stage_x_travels": [0.0, 60.0],
            "stage_yz_bodies": ["Stage_Y_Table", "Stage_X_Carriage", "Upper_Y_Knob", "Lower_X_Knob"],
            "stage_yz_corners": [[-15.0, -7.0], [-15.0, 4.5], [15.0, -7.0], [15.0, 4.5]],
            "rotating_gears": [
                {
                    "name": "VarA_Focus_Knob_Gear",
                    "body": "VarA_Focus_Knob_Gear",
                    "origin": [X_HORN_FACE, AXIS_Y, AXIS_Z],
                    "axis": [-1.0, 0.0, 0.0],
                    "clamped_knob": "Fine_Focus_Knobs",
                    "coupled_pinion": {
                        "body": "VarA_Focus_Motor_Pinion",
                        "origin": [X_HORN_FACE, AXIS_Y, 135.5],
                        "axis": [-1.0, 0.0, 0.0],
                        "ratio": -1.5,  # -36/24 opposite spin!
                    },
                }
            ],
        },
        "fasteners": [
            # 3x On-Microscope 360-deg Upper-Spine Collar M3x20 SHCS (entering cleanly from +X!)
            {"name": "Collar_Front_M3",     "origin_xyz": [11.5, 68.3, 178.0],  "axis_dir": [1, 0, 0],  "head_dia": 5.5, "shaft_len": 20.0, "driver_reach_mm": 45.0, "stage": "on_microscope"},
            {"name": "Collar_RearLow_M3",   "origin_xyz": [11.5, 126.2, 162.5], "axis_dir": [1, 0, 0],  "head_dia": 5.5, "shaft_len": 20.0, "driver_reach_mm": 45.0, "stage": "on_microscope"},
            {"name": "Collar_RearHigh_M3",  "origin_xyz": [11.5, 126.2, 176.5], "axis_dir": [1, 0, 0],  "head_dia": 5.5, "shaft_len": 20.0, "driver_reach_mm": 45.0, "stage": "on_microscope"},
            # Fine Knob Split-Collar Direct-Tap Pinch M3x16 SHCS (entering cleanly from -Y!)
            {"name": "KnobGear_Pinch_M3",   "origin_xyz": [-50.5, 84.0, 79.5],  "axis_dir": [0, -1, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            # 4x XL430 M2.5 Mounting SHCS (bolted on bench BEFORE mounting pinion on horn!)
            {"name": "Servo_M25_BotFront",  "origin_xyz": [-64.8, 79.5, 127.5], "axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_Focus_Motor_Pinion", "VarA_Focus_Knob_Gear"]},
            {"name": "Servo_M25_BotRear",   "origin_xyz": [-64.8, 101.5, 127.5],"axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_Focus_Motor_Pinion", "VarA_Focus_Knob_Gear"]},
            {"name": "Servo_M25_TopFront",  "origin_xyz": [-64.8, 79.5, 167.5], "axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_Focus_Motor_Pinion", "VarA_Focus_Knob_Gear"]},
            {"name": "Servo_M25_TopRear",   "origin_xyz": [-64.8, 101.5, 167.5],"axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_Focus_Motor_Pinion", "VarA_Focus_Knob_Gear"]},
            # 4x Pinion-to-Horn M2.0 SHCS (100% open on microscope from -X!)
            {"name": "Pinion_M2_Rear",      "origin_xyz": [-73.4, 98.5, 135.5], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Pinion_M2_Front",     "origin_xyz": [-73.4, 82.5, 135.5], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Pinion_M2_Top",       "origin_xyz": [-73.4, 90.5, 143.5], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Pinion_M2_Bot",       "origin_xyz": [-73.4, 90.5, 127.5], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "on_microscope"},
        ],
        "assembly_paths": [
            # Step 1: Left bracket + pre-bolted XL430 slides straight onto microscope left spine/neck along +X (pull-off -X)
            {"name": "Install_BracketLeft",  "bodies": ["VarA_Focus_Bracket_Left", "XL430_W250_T"], "vector": [-1, 0, 0], "distance_mm": 60.0, "steps": 8, "against": "microscope"},
            # Step 2: Right 360-deg collar half slides straight onto right upper spine along -X (pull-off +X)
            {"name": "Install_CollarRight",  "bodies": ["VarA_Focus_Collar_Right"], "vector": [1, 0, 0], "distance_mm": 55.0, "steps": 8, "against": "microscope", "already_installed": ["VarA_Focus_Bracket_Left", "XL430_W250_T"]},
            # Step 3: Fine-knob clamp gear slides straight onto left fine focus knob underneath installed bracket (hub +6.9 mm clear!)
            {"name": "Install_KnobGear",     "bodies": ["VarA_Focus_Knob_Gear"], "vector": [-1, 0, 0], "distance_mm": 55.0, "steps": 8, "against": "microscope", "already_installed": ["VarA_Focus_Bracket_Left", "VarA_Focus_Collar_Right", "XL430_W250_T"]},
            # Step 4: Motor pinion slides straight onto XL430 horn along +X (pull-off -X)
            {"name": "Install_MotorPinion",  "bodies": ["VarA_Focus_Motor_Pinion"], "vector": [-1, 0, 0], "distance_mm": 40.0, "steps": 6, "against": "all_other"},
        ],
        "ratio_swaps": [
            {"name": "VarA_1to1_30T_30T",   "params": {"focus_motor_teeth": "30", "focus_knob_teeth": "30"}},
            {"name": "VarA_2to1_20T_40T",   "params": {"focus_motor_teeth": "20", "focus_knob_teeth": "40"}},
        ],
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote verification manifest: {MANIFEST_OUT}")
    return manifest


def main() -> None:
    print("=== Building Variant A Focus (`cad/parts/01_var_a_focus.sc`) — Strict Bottom-Up ===")
    tmp_ctx = SC.PARTS_DIR / "_tmp_var_a_focus_ctx.sc"
    res_ctx = SC.run_script(
        build_var_a_focus_commands(strip_refs=False),
        save_file=tmp_ctx,
        param_check="strict",
    )
    ctx_bodies = res_ctx.get("bodies", [])
    print(f"Context build OK! Total bodies (with refs): {len(ctx_bodies)}")
    for b in ctx_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:28s} closed={str(b['closed']):5s} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    ref_names = [b["name"] for b in ctx_bodies if not b["name"].startswith("VarA_")]
    mod_names = [b["name"] for b in ctx_bodies if b["name"].startswith("VarA_")]
    print("Stripping Ref_* bodies:", ref_names)

    # Render crisp multi-angle inspection snapshots (with full microscope context + standalone parts!)
    _snap(tmp_ctx, SHOT_DIR / "var_a_focus_left_iso.png",  {"target": [-35.0, 92.0, 140.0], "yaw": 0.95,  "pitch": 0.28, "distance": 215.0})
    _snap(tmp_ctx, SHOT_DIR / "var_a_focus_rear_iso.png",  {"target": [-10.0, 105.0, 148.0], "yaw": 2.35, "pitch": 0.30, "distance": 210.0})
    _snap(tmp_ctx, SHOT_DIR / "var_a_focus_right_iso.png", {"target": [10.0, 95.0, 162.0],  "yaw": -1.15, "pitch": 0.32, "distance": 175.0})

    # Build FINAL clean `cad/parts/01_var_a_focus.sc` with exact Ref_* removal as final timeline feature!
    res_fin = SC.run_script(
        build_var_a_focus_commands(strip_refs=True, ref_body_names=ref_names),
        save_file=OUT_SC,
        param_check="strict",
    )
    fin_bodies = res_fin.get("bodies", [])
    print(f"\nSaved CLEAN `{OUT_SC}` OK! Surviving bodies: {len(fin_bodies)} (ZERO leaked Ref_* bodies!)")
    for b in fin_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:28s} closed={str(b['closed']):5s} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    _snap(OUT_SC, SHOT_DIR / "var_a_focus_parts_only.png", {"target": [-25.0, 96.0, 142.0], "yaw": 0.85, "pitch": 0.35, "distance": 195.0})
    tmp_ctx.unlink(missing_ok=True)

    assert len(fin_bodies) == 4 and all(b["name"].startswith("VarA_Focus_") and b["closed"] for b in fin_bodies)
    write_manifest([b["name"] for b in fin_bodies])
    print("\n01_VAR_A_FOCUS.SC BUILD SUCCEEDED!")


if __name__ == "__main__":
    main()
