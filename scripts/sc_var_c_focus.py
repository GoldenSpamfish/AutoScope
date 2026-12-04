"""Phase 2 (Variant C — Sleek Low-Profile Fine-Pitch S-Curve Saddle, m=1.0 mm, 30T:45T): `cad/parts/01_var_c_focus.sc`.

Strict `solidcraft-bottom-up/SKILL.md` workflow:
  1. `component.insert_design` of sibling Tier-0 parts in `cad/parts/` (`00_microscope_frame.sc`,
     `00_focus_knobs.sc`, `00_xl430_w250_t.sc`) with `Ref_` prefix and ZERO `../` paths.
  2. Distinct architectural & aesthetic identity vs Variant A:
     - **Fine-pitch whisper-quiet gear train**: `focus_gear_module = 1.0 mm`, `30T:45T` (1.5:1, C=37.5 mm),
       slimmer `gear_face_width = 7.5 mm` (0.5 mm narrower X overhang: `X_min = -72.90 mm`!).
     - **Low-profile razor-flush roofline (`Z_max = 180.50 mm` — 2.5 mm lower than Variant A!)**:
       ONE unbroken horizontal top line from the servo front plate straight across the 360-deg upper-spine saddle!
     - **Sweeping `R16` S-Curve Cantilever Exo-Frame (ZERO lower-neck cheeks!)**:
       Springs directly from the compact `Z = [155.25, 180.5]` 360-deg upper-spine saddle and curves
       gracefully down to the contoured servo shroud, leaving the entire white lower neck (`Z = 52.5..155`)
       100% open & exposed while cutting ~20%+ printed mass!
     - **`Fridge_Bracket` sculpted recessed truss pockets** following the sweeping cantilever arch load path
       (`R3.5` corners, `R1.0-1.3` floor fillets, `0.6 mm` rim chamfers), continuous `R1.6` contour fillets,
       and `R1.2` continuous 360-deg front-plate perimeter loop!
     - **Flush Integrated Rear TTL Wire Channel** carved cleanly into the right collar outer rear wall
       (ZERO protruding cable clip, tighter `X_max = +23.2 mm` and `Y_max = 130.5 mm` envelope!).
     - **OEM-Integrated Palette**: Matte Dark-Charcoal saddle & cowl (`[48, 52, 58]`) + Teal-Cyan 45T knob gear
       + Amber-Orange 30T motor pinion!
  3. Final feature: `solid.remove` strips ALL `Ref_*` bodies so `cad/parts/01_var_c_focus.sc` exports
     ONLY the 4 clean `VarC_Focus_*` solid bodies with ZERO leaked reference bodies!

Also writes `scans/analysis/var_c_focus_manifest.json` formatted directly for `scripts/sc_verify_design.py`.

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_var_c_focus
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import scripts.sc_helpers as SC

OUT_SC = SC.PARTS_DIR / "01_var_c_focus.sc"
MANIFEST_OUT = SC.REPO_ROOT / "scans" / "analysis" / "var_c_focus_manifest.json"
SHOT_DIR = Path(r"C:\Users\Fish\.gemini\antigravity\brain\7367a685-5476-4dcc-97d4-f5c587914017\scratch\var_c_focus")

AXIS_Y = 90.5
AXIS_Z = 98.0
X_CASE_FRONT = -61.50
X_PLATE_OUT = -64.80
X_HORN_FACE = X_CASE_FRONT - 3.90      # -65.40 mm (+0.60 mm clear of mounting plate!)
X_SERVO_CENTER = X_CASE_FRONT + 17.00  # -44.50 mm


def focus_servo_matrix(center_dist_expr: SC.Coord = "98 mm + focus_center_dist") -> List[SC.Coord]:
    return [0, 0, -1, X_SERVO_CENTER, 1, 0, 0, AXIS_Y, 0, -1, 0, center_dist_expr]


def _xy(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    """Sketch (u,v)=(+X,+Z), normal=-Y (direction='negative' extrudes +Y)."""
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _xz_pos_y(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    """Sketch (u,v)=(-X,+Z), normal=+Y (direction='negative' extrudes -Y)."""
    return {"origin": [ox, oy, oz], "x_dir": [-1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    """Sketch (u,v)=(+Y,+Z), normal=+X (direction='negative' extrudes -X)."""
    return {"origin": [ox, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _pbr_3dprint() -> Dict[str, float]:
    return {"metallic": 0.0, "roughness": 0.40, "dielectric_ior": 1.49}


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


def build_var_c_focus_commands(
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
    """Build Variant C Focus Mod commands (100% bottom-up Tier-1 part file)."""
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="01_VarC_Focus"),
        # Shared/variant-driving parameters ONLY (fine-pitch m=1.0 mm, 30T:45T, slim 7.5 mm face width!)
        SC.add_param("focus_gear_module", "1 mm", comment="Variant C fine-pitch whisper-quiet spur gear module"),
        SC.add_param("focus_motor_teeth", "30", unit="", comment="Variant C Focus XL430 motor pinion teeth"),
        SC.add_param("focus_knob_teeth", "45", unit="", comment="Variant C Focus fine-knob clamp gear teeth"),
        SC.add_param(
            "focus_center_dist",
            "(focus_motor_teeth + focus_knob_teeth) * focus_gear_module / 2",
            comment="37.50 mm default (30:45 @ 1.0 mm)",
        ),
        SC.add_param("gear_face_width", "7.5 mm", comment="Slim 7.5 mm fine-pitch gear face width"),
        SC.add_param("gear_backlash", "0.16 mm", comment="Fine-pitch 0.4 mm FDM tooth backlash"),
        SC.add_param("print_clearance", "0.25 mm", comment="0.4 mm FDM slip clearance"),
        SC.add_param("m3_hole_dia", "3.3 mm", comment="M3 clearance hole diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="Direct thread-into-plastic M3 tap hole diameter"),
        # Tier-0 static context inserts (same folder cad/parts/ -> ZERO ../)
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Ref_Frame"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Ref_Focus_Knobs"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_Focus_Servo", matrix=focus_servo_matrix()),
        SC.activate_component("root"),
    ]

    x_sp_l = "-17 mm - print_clearance"             # -17.25 mm (left upper spine)
    x_sd_out = "-17 mm - print_clearance - 9.0 mm"  # -26.25 mm (sits solidly on Z=155 shoulder, +1.25 clear of XL430 -27.5!)
    x_sp_r = "17 mm + print_clearance"              # +17.25 mm (right upper spine)
    x_cr_out = "17 mm + print_clearance + 5.95 mm"  # +23.20 mm (slim sleek right saddle wall!)
    y_sp_f = "77.35 mm - print_clearance"           # 77.10 mm
    y_sp_r = "115.85 mm + print_clearance"          # 116.10 mm
    z_sh = "155 mm + print_clearance"               # 155.25 mm
    z_servo = "98 mm + focus_center_dist"           # 135.50 mm
    z_plate_bot = "98 mm + focus_center_dist - 15 mm"   # 120.50 mm
    z_plate_top = "98 mm + focus_center_dist + 45 mm"   # 180.50 mm (razor-flush with upper-spine saddle top!)
    z_roof_bot = "98 mm + focus_center_dist + 39.5 mm"  # 175.00 mm (5.5 mm sleek top roof, +4.25 clear of XL430!)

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
    # BODY 1: VarC_Focus_Saddle_Left (Low-Profile 360-deg Saddle + Sweeping R16 S-Curve Cantilever Cowl!)
    # ==========================================================================
    b_left = "VarC_Focus_Saddle_Left"

    # 1a. Low-Profile Upper-Spine Saddle — Left & Rear Wrap (Z = [155.25, 180.50], height 25.25 mm!)
    #     ZERO lower-neck protrusion below Z=155.25! Front flush at Y=70.4 (+0.90 clear of Stage dY=+15!)
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, z_sh), name="VC_Left_SaddleWrap_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [x_sd_out, "70.4 mm"],
                ["-7 mm",  "70.4 mm"],    # Clear of Ø7.5 Z-stop thumbscrew (X=[-3.75,+3.75], Z<=171.55)!
                ["-7 mm",  y_sp_f],
                [x_sp_l,   y_sp_f],
                [x_sp_l,   y_sp_r],
                ["-1 mm",  y_sp_r],       # 2 mm rear clamp gap (-1..+1)
                ["-1 mm",  "130.5 mm"],   # Slim 14.4 mm rear wrap (1.0 mm shorter +Y overhang than Var A!)
                [x_sd_out, "130.5 mm"],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="180.5 mm - 155 mm - print_clearance",  # Z = [155.25, 180.50]
            operation="new",
            name="VC_Left_SaddleWrap_Ext",
            body_name=b_left,
        ),
    ], f_left)

    # 1b. Front Upper-Spine Bridge Above Z-Stop (Z = [172.3, 180.5], X = [-19.5, -1.0], Y = [63.8, 77.10])
    #     Completes TRUE 360-deg closed clamp right above Z-stop (+0.75 mm clear of Z=171.55)!
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, 172.3), name="VC_Left_FrontBridge_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["-19.5 mm", "63.8 mm"],
                ["-1 mm",    "63.8 mm"],
                ["-1 mm",    y_sp_f],
                ["-19.5 mm", y_sp_f],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="8.2 mm",  # Z = [172.3, 180.5] flush with saddle & cowl roofline!
            operation="join",
            targets=[b_left],
            name="VC_Left_FrontBridge_Ext",
        ),
    ], f_left)

    # 1c. Sweeping R16 S-Curve Cantilever Exo-Frame Cheeks (ZERO lower-neck bulk!)
    #     Front cheek Y=[70.4, 74.8] (4.4 mm: +0.90 clear of Stage dY=+15, +1.45 clear of XL430!)
    #     Rear cheek  Y=[108.0, 113.5] (5.5 mm: +3.25 clear of XL430!)
    #     Razor-flush horizontal roofline at Z=180.50; sweeping R16 concave under-arch leaves
    #     the entire white lower neck & coarse knob wide open!
    arch_pts = [
        [X_PLATE_OUT, 120.5],
        [-54.5,       120.5],
        [-47.5,       155.25],
        [-21.25,      155.25],
        [-21.25,      180.5],
        [X_PLATE_OUT, 180.5],
    ]
    arch_radii = [0.0, 10.0, 16.0, 0.0, 0.0, 0.0]
    for tag, y0, thick in [("FrontArch", 70.4, "4.4 mm"), ("RearArch", 108.0, "5.5 mm")]:
        _add([
            SC.cmd("sketch.create", plane=_xz(0.0, y0, 0.0), name=f"VC_Left_{tag}_Sk"),
            *SC.rounded_polygon_cmds(arch_pts, radii=arch_radii, constrain=True),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=thick,
                direction="negative",  # _xz normal=-Y -> negative extrudes +Y!
                operation="join",
                targets=[b_left],
                name=f"VC_Left_{tag}_Ext",
            ),
        ], f_left)

    # 1d. Sleek Monocoque Top Arch Roof (Z=[175.0, 180.5], X=[-64.8, -44.0], Y=[70.4, 113.5])
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, z_roof_bot), name="VC_Left_TopRoof_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [f"{X_PLATE_OUT} mm", "70.4 mm"],
                ["-44 mm",            "70.4 mm"],
                ["-44 mm",            "113.5 mm"],
                [f"{X_PLATE_OUT} mm", "113.5 mm"],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="5.5 mm",  # Z = [175.0, 180.5] flush roofline!
            operation="join",
            targets=[b_left],
            name="VC_Left_TopRoof_Ext",
        ),
    ], f_left)

    # 1e. 3.3 mm XL430 Front Mounting Plate (X=[-64.80, -61.50], Y=[70.4, 113.5], Z=[120.5, 180.5])
    _add([
        SC.cmd("sketch.create", plane=_yz(X_CASE_FRONT, 0.0, 0.0), name="VC_Left_FrontPlate_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["70.4 mm",  z_plate_bot],
                ["113.5 mm", z_plate_bot],
                ["113.5 mm", z_plate_top],
                ["70.4 mm",  z_plate_top],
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
            name="VC_Left_FrontPlate_Ext",
        ),
    ], f_left)

    # 1f. Parametric XL430 Horn Slot (Ø23 ± 2.5 mm) + 4x Recessed M2.5 Backlash Slots (±2.5 mm)
    m25_pts = [(-11.0, -8.0), (11.0, -8.0), (-11.0, 32.0), (11.0, 32.0)]
    slot_plane_thru = {"origin": [f"{X_CASE_FRONT + 0.5} mm", f"{AXIS_Y} mm", z_servo], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    slot_cmds = [SC.cmd("sketch.create", plane=slot_plane_thru, name="VC_Left_BacklashSlots_Sk")]
    slot_cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[0.0, -2.5], p1=[0.0, 2.5], width="23 mm"))
    for sy, sz in m25_pts:
        slot_cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sy, sz - 2.5], p1=[sy, sz + 2.5], width="2.8 mm"))
    slot_cmds.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="5.0 mm", direction="negative", operation="cut", targets=[b_left], name="VC_Left_BacklashSlots_Cut"),
    ])
    _add(slot_cmds, f_left)

    slot_plane_cb = {"origin": [f"{X_PLATE_OUT - 0.5} mm", f"{AXIS_Y} mm", z_servo], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    cb_cmds = [SC.cmd("sketch.create", plane=slot_plane_cb, name="VC_Left_M25Cbore_Sk")]
    for sy, sz in m25_pts:
        cb_cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sy, sz - 2.5], p1=[sy, sz + 2.5], width="5.2 mm"))
    cb_cmds.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="1.8 mm", direction="positive", operation="cut", targets=[b_left], name="VC_Left_M25Cbore_Cut"),
    ])
    _add(cb_cmds, f_left)

    # 1g. 3x Deep Direct-Tap M3 Clamping Holes (m3_tap_dia = 2.8 mm, 13.0 mm engagement X=[-14.0, -1.0]!)
    #     1 Front Upper-Spine M3 at (Y=68.5, Z=176.4) + 2 Rear Upper-Spine M3 at (Y=125.6, Z=161.5 & 174.5)
    _add([
        SC.cmd("sketch.create", plane=_yz(-0.5, 0.0, 0.0), name="VC_Left_M3TapHoles_Sk"),
        SC.cmd("sketch.circle.center", center=[68.5, 176.4], diameter="m3_tap_dia"),
        SC.cmd("sketch.circle.center", center=[125.6, 161.5], diameter="m3_tap_dia"),
        SC.cmd("sketch.circle.center", center=[125.6, 174.5], diameter="m3_tap_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="13.5 mm", direction="negative", operation="cut", targets=[b_left], name="VC_Left_M3TapHoles_Cut"),
    ], f_left)

    # 1h. `Fridge_Bracket` Sculpted Arch Truss Pockets on Front Arch, Rear Arch, & Top Roof!
    #     Follows the sweeping cantilever arch load path cleanly with R3.5 corners + floor fillets + rim chamfers!
    _add(SC.truss_pocket_cmds(
        plane=_xz(0.0, 70.4, 0.0),
        name="VC_Left_FrontArchTruss",
        pts=[[-58.5, 160.0], [-29.0, 160.0], [-29.0, 174.8], [-58.5, 174.8]],
        depth=1.8,
        target_body=b_left,
        corner_r=3.5,
        floor_r=1.0,
        rim_chamfer=0.55,
        direction="negative",
    ), f_left)
    _add(SC.truss_pocket_cmds(
        plane=_xz_pos_y(0.0, 113.5, 0.0),
        name="VC_Left_RearArchTruss",
        pts=[[29.0, 160.0], [58.5, 160.0], [58.5, 174.8], [29.0, 174.8]],
        depth=2.4,
        target_body=b_left,
        corner_r=3.5,
        floor_r=1.2,
        rim_chamfer=0.6,
        direction="negative",
    ), f_left)
    _add(SC.truss_pocket_cmds(
        plane=_xy(0.0, 0.0, 180.5),
        name="VC_Left_RoofPocket",
        pts=[[-60.0, 76.5], [-48.0, 76.5], [-48.0, 106.5], [-60.0, 106.5]],
        depth=2.0,
        target_body=b_left,
        corner_r=3.5,
        floor_r=1.0,
        rim_chamfer=0.55,
        direction="negative",
    ), f_left)

    # 1i. Generous Organic Structural & Ergonomic Continuous Fillets!
    _add([
        SC.fillet_edges(
            [
                [-54.0, 108.0, 175.0],   # Rear arch to top roof internal root (+3.25 clear of XL430!)
                [-61.5, 108.0, 150.0],   # Front plate to rear arch internal vertical root
                [-61.5, 90.5, 175.0],    # Front plate to top roof internal horizontal root
                [-26.25, 113.5, 168.0],  # Rear arch to rear saddle boss outer junction
            ],
            3.0, body=b_left, tangent_chain=False, fit="reduce", name="VC_Left_StructFillets_R3",
        ),
        SC.fillet_edges(
            [
                [-54.0, 74.8, 175.0],    # Front arch to top roof internal root (+1.45 clear of XL430 -> R1.2!)
                [-61.5, 74.8, 150.0],    # Front plate to front arch internal vertical root
            ],
            1.2, body=b_left, tangent_chain=False, fit="reduce", name="VC_Left_FrontRootFillets_R1_2",
        ),
        SC.fillet_edges(
            [
                [-54.0, 70.4, 180.5],    # Continuous flush front top edge (rolls all the way across saddle!)
                [-54.0, 113.5, 180.5],   # Continuous flush rear top edge (rolls across R3 root onto saddle!)
                [-60.0, 70.4, 120.5],    # Sweeping R10->R16 front S-curve under-arch contour (tangent chain!)
                [-60.0, 113.5, 120.5],   # Sweeping R10->R16 rear S-curve under-arch contour (tangent chain!)
            ],
            1.6, body=b_left, tangent_chain=True, fit="reduce", name="VC_Left_ScurveContours_R1_6",
        ),
        SC.fillet_edges(
            [
                [-64.8, 90.5, 180.5],    # Continuous 360-deg front-plate perimeter loop!
            ],
            1.2, body=b_left, tangent_chain=True, fit="reduce", name="VC_Left_FrontLoop_R1_2",
        ),
        SC.fillet_edges(
            [
                [-44.0, 90.5, 180.5],    # Top roof rear outer edge
                [-26.25, 130.5, 168.0],  # Rear-left saddle vertical corner
                [-14.0, 130.5, 180.5],   # Rear saddle top outer edge
                [-14.0, 130.5, 155.25],  # Rear saddle bottom outer edge
                [-19.5, 63.8, 176.4],    # Front ear left vertical corner
                [-10.0, 63.8, 180.5],    # Front bridge top outer edge
                [-10.0, 63.8, 172.3],    # Front bridge bottom outer edge (over Z-stop!)
            ],
            1.6, body=b_left, tangent_chain=False, fit="reduce", name="VC_Left_SaddleEdges_R1_6",
        ),
    ], f_left)
    cmds.append(SC.assign_appearance(bodies=[b_left], color=SC.COLOR_DARK_CHARCOAL, pbr=_pbr_3dprint()))

    # ==========================================================================
    # BODY 2: VarC_Focus_Collar_Right (Sleek Low-Profile 360-deg Saddle Right + Flush TTL Channel!)
    # ==========================================================================
    b_right = "VarC_Focus_Collar_Right"

    # 2a. Right Low-Profile Saddle Wall (Z = [155.25, 180.50], slim X_max = +23.20 mm!)
    #     Front bridge ends at Y=72.4 (+0.55 clear of Y=68.5 driver); rear bridge ends at Y=121.5
    #     (+0.75 clear of Y=125.6 driver -> 5.4 mm solid bridge & 100% open Gate 3 driver access!).
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, z_sh), name="VC_Right_SaddleMain_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["7 mm",    "72.4 mm"],   # Lower front shoulder bridge (clear of Z-stop!)
                [x_cr_out,  "72.4 mm"],   # Slim outer side (+23.20, 72.4)
                [x_cr_out,  "121.5 mm"],  # Rear bridge corner (+23.20, 121.5 — 5.4 mm solid bridge!)
                ["11.5 mm", "121.5 mm"],  # Stepped open-access rear clamping ear
                ["11.5 mm", "130.5 mm"],  # Rear ear outer face (1.0 mm tighter than Var A!)
                ["1 mm",    "130.5 mm"],  # 2 mm rear clamp gap
                ["1 mm",    y_sp_r],
                [x_sp_r,    y_sp_r],
                [x_sp_r,    y_sp_f],
                ["7 mm",    y_sp_f],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="180.5 mm - 155 mm - print_clearance",  # Z = [155.25, 180.50]
            operation="new",
            name="VC_Right_SaddleMain_Ext",
            body_name=b_right,
        ),
    ], f_right)

    # 2b. Front Clamping Ear Above Z-Stop (Z = [172.3, 180.5], X = [+1.0, +11.5], Y = [63.8, 77.10])
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, 172.3), name="VC_Right_FrontEar_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["1 mm",    "63.8 mm"],
                ["11.5 mm", "63.8 mm"],
                ["11.5 mm", "72.4 mm"],
                ["20 mm",   "72.4 mm"],
                ["20 mm",   y_sp_f],
                ["1 mm",    y_sp_f],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="8.2 mm", operation="join", targets=[b_right], name="VC_Right_FrontEar_Ext"),
    ], f_right)

    # 2c. Flush Integrated Recessed Rear TTL Wire Channel (carved cleanly INTO rear corner Y=[118.2, 121.5], X=[19.8, 23.2]!)
    #     ZERO protruding ear/clip -> keeps exact sleek silhouette while routing 3-pin TTL wire cleanly vertically!
    _add([
        SC.cmd("sketch.create", plane=_xy(0.0, 0.0, 155.0), name="VC_Right_WireChannel_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                ["19.2 mm", "119.0 mm"],
                ["21.8 mm", "119.0 mm"],
                ["21.8 mm", "122.2 mm"],
                ["19.2 mm", "122.2 mm"],
            ],
            closed=True,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="26.0 mm", operation="cut", targets=[b_right], name="VC_Right_WireChannel_Cut"),
    ], f_right)

    # 2d. 3x M3 Clearance Holes (`m3_hole_dia = 3.3 mm`) + Ø6.2 mm SHCS Counterbores (X=[+9.0, +11.5])
    _add([
        SC.cmd("sketch.create", plane=_yz(0.5, 0.0, 0.0), name="VC_Right_M3Clear_Sk"),
        SC.cmd("sketch.circle.center", center=[68.5, 176.4], diameter="m3_hole_dia"),
        SC.cmd("sketch.circle.center", center=[125.6, 161.5], diameter="m3_hole_dia"),
        SC.cmd("sketch.circle.center", center=[125.6, 174.5], diameter="m3_hole_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="13 mm", direction="positive", operation="cut", targets=[b_right], name="VC_Right_M3Clear_Cut"),
        SC.cmd("sketch.create", plane=_yz(12.0, 0.0, 0.0), name="VC_Right_M3Cbore_Sk"),
        SC.cmd("sketch.circle.center", center=[68.5, 176.4], diameter="6.2 mm"),
        SC.cmd("sketch.circle.center", center=[125.6, 161.5], diameter="6.2 mm"),
        SC.cmd("sketch.circle.center", center=[125.6, 174.5], diameter="6.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="3.0 mm", direction="negative", operation="cut", targets=[b_right], name="VC_Right_M3Cbore_Cut"),
    ], f_right)

    # 2e. Recessed `Fridge_Bracket` Side Truss Pocket on Right Saddle Outer Wall (`X = +23.20`)!
    _add(SC.truss_pocket_cmds(
        plane=_yz(23.2, 0.0, 0.0),
        name="VC_Right_SidePocket",
        pts=[[80.0, 160.2], [113.0, 160.2], [113.0, 175.5], [80.0, 175.5]],
        depth=2.0,
        target_body=b_right,
        corner_r=3.5,
        floor_r=1.0,
        rim_chamfer=0.55,
        direction="negative",
    ), f_right)

    # 2f. Generous Structural & Ergonomic Fillets on Right Saddle!
    _add([
        SC.fillet_edges(
            [
                [11.5, 121.5, 168.0],    # Rear bolt ear vertical root
                [11.5, 72.4, 176.4],     # Front bolt ear vertical root
            ],
            2.5, body=b_right, tangent_chain=False, fit="reduce", name="VC_Right_StructFillets_R2_5",
        ),
        SC.fillet_edges(
            [
                [23.2, 72.4, 168.0],     # Right outer front vertical edge
                [23.2, 121.5, 168.0],    # Right outer rear vertical edge
                [23.2, 95.0, 180.5],     # Right outer top edge
                [23.2, 95.0, 155.25],    # Right outer bottom edge
                [11.5, 130.5, 168.0],    # Rear ear outer vertical corner
                [6.0, 130.5, 180.5],     # Rear ear top outer edge
                [6.0, 130.5, 155.25],    # Rear ear bottom outer edge
                [11.5, 63.8, 176.4],     # Front ear outer vertical corner
                [6.0, 63.8, 180.5],      # Front ear top outer edge
                [6.0, 63.8, 172.3],      # Front ear bottom outer edge
            ],
            1.8, body=b_right, tangent_chain=False, fit="reduce", name="VC_Right_ErgoFillets_R1_8",
        ),
    ], f_right)
    cmds.append(SC.assign_appearance(bodies=[b_right], color=SC.COLOR_DARK_CHARCOAL, pbr=_pbr_3dprint()))

    # ==========================================================================
    # BODY 3: VarC_Focus_Knob_Gear (Fine-Pitch 45T @ 1.0 mm, Slim 7.5 mm + Compact 360-deg Clear Ear!)
    # ==========================================================================
    b_kgear = "VarC_Focus_Knob_Gear"
    gcmds, gf = _named_gear(
        "VC_KnobGear",
        pattern_name="CircularPattern1",
        module_expr="focus_gear_module",
        teeth_expr="focus_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[f"{X_HORN_FACE} mm", f"{AXIS_Y} mm", f"{AXIS_Z} mm"],
        axis="-X",
        rotation_deg_expr="90",
        bore_dia_expr="14 mm",
        operation="new",
        body_name=b_kgear,
    )
    cmds.extend(gcmds)
    f_kgear.extend(gf)

    # 3b. Native 360-deg Revolve: Solid Hub (-65.40..-60.75) + 3.7-deg Tapered Collar (-60.75..-45.50)
    r_knob_45_5 = 12.25 - 0.5 * math.tan(math.radians(3.7))
    r_knob_60_75 = 12.25 - 15.75 * math.tan(math.radians(3.7))
    _add([
        SC.cmd("sketch.create", plane=_xz(0.0, AXIS_Y, 0.0), name="VC_KnobGear_Collar_Sk"),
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
            name="VC_KnobGear_Collar_Rev",
        ),
        # Compact 360-deg-clear direct-tap M3 pinch ear (X=[-60.8, -46.2], R_swept=23.3 mm -> +2.9 mm clear of XL430!)
        SC.cmd("sketch.create", plane=_xz(0.0, AXIS_Y - 6.5, 0.0), name="VC_KnobGear_PinchEar_Sk"),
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
        SC.cmd("solid.extrude", distance="16.8 mm", direction="negative", operation="join", targets=[b_kgear], name="VC_KnobGear_PinchEar_Ext"),
        SC.cmd("sketch.create", plane=_yz(-45.0, 0.0, 0.0), name="VC_KnobGear_SplitSlot_Sk"),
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
        SC.cmd("solid.extrude", distance="15 mm", direction="negative", operation="cut", targets=[b_kgear], name="VC_KnobGear_SplitSlot_Cut"),
        SC.cmd("sketch.create", plane=_xz(0.0, AXIS_Y - 7.0, 0.0), name="VC_KnobGear_M3Tap_Sk"),
        SC.cmd("sketch.circle.center", center=[-50.5, AXIS_Z - 18.5], diameter="m3_tap_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="18.0 mm", direction="negative", operation="cut", targets=[b_kgear], name="VC_KnobGear_M3Tap_Cut"),
        SC.cmd("sketch.create", plane=_xz(0.0, AXIS_Y - 7.0, 0.0), name="VC_KnobGear_M3Clear_Sk"),
        SC.cmd("sketch.circle.center", center=[-50.5, AXIS_Z - 18.5], diameter="m3_hole_dia"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="6.8 mm", direction="negative", operation="cut", targets=[b_kgear], name="VC_KnobGear_M3Clear_Cut"),
        SC.fillet_edges(
            [
                [X_HORN_FACE, AXIS_Y, AXIS_Z + 15.6],
                [-45.5, AXIS_Y, AXIS_Z + 15.6],
            ],
            1.2, body=b_kgear, tangent_chain=True, fit="reduce", name="VC_KnobGear_HubFillets_R1_2",
        ),
        SC.fillet_edges(
            [
                [-50.5, 84.0, AXIS_Z - 21.6],
                [-50.5, 100.8, AXIS_Z - 21.6],
                [-46.2, 86.8, AXIS_Z - 21.6],
                [-46.2, 96.0, AXIS_Z - 21.6],
            ],
            2.0, body=b_kgear, tangent_chain=False, fit="reduce", name="VC_KnobGear_EarFillets_R2",
        ),
    ], f_kgear)
    cmds.append(SC.assign_appearance(bodies=[b_kgear], color=SC.COLOR_TEAL_CYAN, pbr=_pbr_3dprint()))

    # ==========================================================================
    # BODY 4: VarC_Focus_Motor_Pinion (Fine-Pitch 30T @ 1.0 mm, Slim 7.5 mm Flat Horn Pinion!)
    # ==========================================================================
    b_pin = "VarC_Focus_Motor_Pinion"
    gcmds, gf = _named_gear(
        "VC_Pinion",
        pattern_name="CircularPattern2",
        module_expr="focus_gear_module",
        teeth_expr="focus_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[f"{X_HORN_FACE} mm", f"{AXIS_Y} mm", z_servo],
        axis="-X",
        rotation_deg_expr="270 + 180 / focus_motor_teeth",
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=b_pin,
    )
    cmds.extend(gcmds)
    f_pin.extend(gf)

    pcd = [(8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)]
    p_thru = {"origin": [f"{X_HORN_FACE + 0.5} mm", f"{AXIS_Y} mm", z_servo], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    p_cb = {"origin": [f"{X_HORN_FACE} mm - gear_face_width - 0.5 mm", f"{AXIS_Y} mm", z_servo], "x_dir": [0, 1, 0], "y_dir": [0, 0, 1]}
    pin_holes: List[SC.Cmd] = [SC.cmd("sketch.create", plane=p_thru, name="VC_Pinion_M2Holes_Sk")]
    for dy, dz in pcd:
        pin_holes.append(SC.cmd("sketch.circle.center", center=[dy, dz], diameter="2.3 mm"))
    pin_holes.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="gear_face_width + 1 mm", direction="negative", operation="cut", targets=[b_pin], name="VC_Pinion_M2Holes_Cut"),
        SC.cmd("sketch.create", plane=p_cb, name="VC_Pinion_M2Cbore_Sk"),
    ])
    for dy, dz in pcd:
        pin_holes.append(SC.cmd("sketch.circle.center", center=[dy, dz], diameter="4.4 mm"))
    pin_holes.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="2.7 mm", direction="positive", operation="cut", targets=[b_pin], name="VC_Pinion_M2Cbore_Cut"),
    ])
    _add(pin_holes, f_pin)
    cmds.append(SC.assign_appearance(bodies=[b_pin], color=SC.COLOR_AMBER_ORANGE, pbr=_pbr_3dprint()))

    # 4 Collapsible Timeline Folders
    cmds.extend([
        SC.group_timeline("1. VarC Saddle Left (Low-Profile 360° + S-Curve Arch)", features=f_left),
        SC.group_timeline("2. VarC Collar Right (360° Saddle + Flush Wire Channel)", features=f_right),
        SC.group_timeline("3. VarC 45T Fine-Pitch Knob Clamp Gear", features=f_kgear),
        SC.group_timeline("4. VarC 30T Fine-Pitch Motor Pinion", features=f_pin),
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
        "name": "Variant C Focus — Sleek Low-Profile Fine-Pitch S-Curve Saddle (30T:45T @ 1.0mm)",
        "context_inserts": [
            {
                "name": "Ctx_VarC_Focus_XL430",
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
                    "name": "VarC_Focus_Knob_Gear",
                    "body": "VarC_Focus_Knob_Gear",
                    "origin": [X_HORN_FACE, AXIS_Y, AXIS_Z],
                    "axis": [-1.0, 0.0, 0.0],
                    "clamped_knob": "Fine_Focus_Knobs",
                    "coupled_pinion": {
                        "body": "VarC_Focus_Motor_Pinion",
                        "origin": [X_HORN_FACE, AXIS_Y, 135.5],
                        "axis": [-1.0, 0.0, 0.0],
                        "ratio": -1.5,  # -45/30 opposite spin!
                    },
                }
            ],
        },
        "fasteners": [
            {"name": "Collar_Front_M3",     "origin_xyz": [11.5, 68.5, 176.4],  "axis_dir": [1, 0, 0],  "head_dia": 5.5, "shaft_len": 20.0, "driver_reach_mm": 45.0, "stage": "on_microscope"},
            {"name": "Collar_RearLow_M3",   "origin_xyz": [11.5, 125.6, 161.5], "axis_dir": [1, 0, 0],  "head_dia": 5.5, "shaft_len": 20.0, "driver_reach_mm": 45.0, "stage": "on_microscope"},
            {"name": "Collar_RearHigh_M3",  "origin_xyz": [11.5, 125.6, 174.5], "axis_dir": [1, 0, 0],  "head_dia": 5.5, "shaft_len": 20.0, "driver_reach_mm": 45.0, "stage": "on_microscope"},
            {"name": "KnobGear_Pinch_M3",   "origin_xyz": [-50.5, 84.0, 79.5],  "axis_dir": [0, -1, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Servo_M25_BotFront",  "origin_xyz": [-64.8, 79.5, 127.5], "axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_Focus_Motor_Pinion", "VarC_Focus_Knob_Gear"]},
            {"name": "Servo_M25_BotRear",   "origin_xyz": [-64.8, 101.5, 127.5],"axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_Focus_Motor_Pinion", "VarC_Focus_Knob_Gear"]},
            {"name": "Servo_M25_TopFront",  "origin_xyz": [-64.8, 79.5, 167.5], "axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_Focus_Motor_Pinion", "VarC_Focus_Knob_Gear"]},
            {"name": "Servo_M25_TopRear",   "origin_xyz": [-64.8, 101.5, 167.5],"axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_Focus_Motor_Pinion", "VarC_Focus_Knob_Gear"]},
            {"name": "Pinion_M2_Rear",      "origin_xyz": [-72.9, 98.5, 135.5], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Pinion_M2_Front",     "origin_xyz": [-72.9, 82.5, 135.5], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Pinion_M2_Top",       "origin_xyz": [-72.9, 90.5, 143.5], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Pinion_M2_Bot",       "origin_xyz": [-72.9, 90.5, 127.5], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 6.0,  "driver_reach_mm": 40.0, "stage": "on_microscope"},
        ],
        "assembly_paths": [
            {"name": "Install_SaddleLeft",   "bodies": ["VarC_Focus_Saddle_Left", "XL430_W250_T"], "vector": [-1, 0, 0], "distance_mm": 60.0, "steps": 8, "against": "microscope"},
            {"name": "Install_CollarRight",  "bodies": ["VarC_Focus_Collar_Right"], "vector": [1, 0, 0], "distance_mm": 55.0, "steps": 8, "against": "microscope", "already_installed": ["VarC_Focus_Saddle_Left", "XL430_W250_T"]},
            {"name": "Install_KnobGear",     "bodies": ["VarC_Focus_Knob_Gear"], "vector": [-1, 0, 0], "distance_mm": 55.0, "steps": 8, "against": "microscope", "already_installed": ["VarC_Focus_Saddle_Left", "VarC_Focus_Collar_Right", "XL430_W250_T"]},
            {"name": "Install_MotorPinion",  "bodies": ["VarC_Focus_Motor_Pinion"], "vector": [-1, 0, 0], "distance_mm": 40.0, "steps": 6, "against": "all_other"},
        ],
        "ratio_swaps": [
            {"name": "VarC_FinePitch_36T_39T", "params": {"focus_motor_teeth": "36", "focus_knob_teeth": "39"}},
            {"name": "VarC_2to1_25T_50T",      "params": {"focus_motor_teeth": "25", "focus_knob_teeth": "50"}},
        ],
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote verification manifest: {MANIFEST_OUT}")
    return manifest


def main() -> None:
    print("=== Building Variant C Focus (`cad/parts/01_var_c_focus.sc`) — Strict Bottom-Up ===")
    tmp_ctx = SC.PARTS_DIR / "_tmp_var_c_focus_ctx.sc"
    res_ctx = SC.run_script(
        build_var_c_focus_commands(strip_refs=False),
        save_file=tmp_ctx,
        param_check="strict",
    )
    ctx_bodies = res_ctx.get("bodies", [])
    print(f"Context build OK! Total bodies (with refs): {len(ctx_bodies)}")
    for b in ctx_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:28s} closed={str(b['closed']):5s} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    ref_names = [b["name"] for b in ctx_bodies if not b["name"].startswith("VarC_")]
    print("Stripping Ref_* bodies:", ref_names)

    _snap(tmp_ctx, SHOT_DIR / "var_c_focus_left_iso.png",  {"target": [-35.0, 92.0, 140.0], "yaw": 0.95,  "pitch": 0.28, "distance": 215.0})
    _snap(tmp_ctx, SHOT_DIR / "var_c_focus_rear_iso.png",  {"target": [-10.0, 105.0, 148.0], "yaw": 2.35, "pitch": 0.30, "distance": 210.0})
    _snap(tmp_ctx, SHOT_DIR / "var_c_focus_right_iso.png", {"target": [10.0, 95.0, 162.0],  "yaw": -1.15, "pitch": 0.32, "distance": 175.0})

    res_fin = SC.run_script(
        build_var_c_focus_commands(strip_refs=True, ref_body_names=ref_names),
        save_file=OUT_SC,
        param_check="strict",
    )
    fin_bodies = res_fin.get("bodies", [])
    print(f"\nSaved CLEAN `{OUT_SC}` OK! Surviving bodies: {len(fin_bodies)} (ZERO leaked Ref_* bodies!)")
    for b in fin_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:28s} closed={str(b['closed']):5s} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    _snap(OUT_SC, SHOT_DIR / "var_c_focus_parts_only.png", {"target": [-25.0, 96.0, 142.0], "yaw": 0.85, "pitch": 0.35, "distance": 195.0})
    tmp_ctx.unlink(missing_ok=True)

    assert len(fin_bodies) == 4 and all(b["name"].startswith("VarC_Focus_") and b["closed"] for b in fin_bodies)
    write_manifest([b["name"] for b in fin_bodies])
    print("\n01_VAR_C_FOCUS.SC BUILD SUCCEEDED!")


if __name__ == "__main__":
    main()
