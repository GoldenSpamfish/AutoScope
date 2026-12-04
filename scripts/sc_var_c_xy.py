"""Phase 2 (Variant C — Sleek Low-Profile Fine-Pitch m=0.8 mm): `cad/parts/01_var_c_xy.sc`.

Strict `solidcraft-bottom-up/SKILL.md` workflow:
  1. `component.insert_design` of sibling Tier-0 parts (`00_stage_y_table.sc`, `00_stage_x_carriage.sc`,
     `00_xy_knobs.sc`, and 2x `00_xl430_w250_t.sc`) as `Ref_*` static context.
  2. Model all Variant C XY parts with ultra-sleek low-profile fine-pitch architecture (`Fridge_Bracket.step` aesthetic):
     - Fine-pitch quiet gear train: `m = 0.8 mm`, `38T:38T` (`C = 30.4 mm`, `gw = 7.0 mm`, `OD = 32.0 mm`):
       * Engineering note on `38T:38T` vs `34T:34T @ m=0.8`: `34T @ m=0.8` has `d_root = 25.2 mm` (only `0.225 mm` radial wall
         around the `d24.75 mm` Upper Y-Knob bore — unprintable!) and at `C=27.2 mm` 90-deg Servo X collides with Servo Y by
         `-1.30 mm`. Upgrading to `38T:38T @ m=0.8` (`C=30.4 mm`) restores a solid `+1.825 mm` radial wall under the Upper Y
         gear teeth, gives `+1.90 mm` servo-to-servo clearance, narrows overall X overhang to `X_max = 95.65 mm`
         (`17.85 mm` narrower than v1 and `2.6 mm` narrower than Var A!), AND gives `+2.98 mm` bellows clearance at `dY=-15 mm`!
     - 90-deg Z-rotated Servo X side-by-side (`X_max = 95.65 mm` incl. 4.5 mm sculpted fairing!).
     - Sleek Gunmetal Charcoal (`[62, 68, 78]`) organic curved shroud (`R5-R6` continuous outer fillets + sculpted
       aerodynamic YZ fairing + twin `Fridge_Bracket` recessed truss pockets w/ R1.5 floor fillets & 0.7 mm rim chamfers).
     - Distinct 3-Axis Front-Right Corner-Wrap Flush Clamp (`VarC_XY_CornerWrap_Clamp`): ultra-slim `5.5 mm` side jaw +
       `2.5 mm` flush over-stage top hooks (w/ 12 mm spring-finger pass-through notch) + front-right corner return lip
       (`X=[48, 66.75], Y=[-58.5, -55.75]`), sliding on/off in ONE crisp diagonal `[+1, -1, 0]` motion!
     - Copper-Bronze (`[204, 122, 62]`) fine-pitch split clamp gears + Emerald-Teal (`[34, 148, 134]`) fine-pitch pinions!
       * Collar-on-Top Upper Y Gear (`Z=[118, 124.8]`, `-Y` M3 bolt at `Z=121.7`) -> 100% unobstructed 360 deg sweep + Gate 3!
       * Ultra-compact Lower X Gear (`Z=[64, 71]` gear, `Z=[71, 78]` collar, `R_swept=15.07 mm`, `+Y` ear facing `-X` LEFT)!
     - Full Gate 3 hex-driver access: 4x d6.4 vertical Spine pass-throughs + d21.6 Pinion Y port + rear vise bolt shifted
       to `Y=+8.0` (Spine extended to `Y=+11.5`, +4.25 mm clear of XY bushing!) for full 14 mm (`5xD`) solid thread engagement!
  3. Final feature: `solid.remove` strips ALL `Ref_*` bodies so `cad/parts/01_var_c_xy.sc` exports ONLY the 6 clean
     Variant C printed bodies with ZERO leaked reference bodies!

Also writes `scans/analysis/var_c_xy_manifest.json` matching `scripts/sc_verify_design.py` schema.

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_var_c_xy
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import scripts.sc_helpers as SC

OUT_SC = SC.PARTS_DIR / "01_var_c_xy.sc"
MANIFEST_OUT = SC.REPO_ROOT / "scans" / "analysis" / "var_c_xy_manifest.json"
SHOT_DIR = SC.REPO_ROOT / "scans" / "analysis" / "sc_var_c_xy_check"

KX, KY = 45.5, 24.5

# Distinct Sleek Variant C Colorway: Gunmetal Charcoal + Copper-Bronze + Emerald-Teal
COLOR_GUNMETAL = [62, 68, 78]
COLOR_COPPER_BRONZE = [204, 122, 62]
COLOR_EMERALD_TEAL = [34, 148, 134]


def servo_y_matrix() -> List[SC.Coord]:
    # HORN UP (+Z), Z_horn = 111.0 -> Z_center = 90.1 (front=107.1, rear=73.1, idler=70.1 -> +10.6 mm above base at dZ=-7!)
    return [1, 0, 0, KX, 0, 1, 0, "24.5 mm - xy_center_dist", 0, 0, 1, 90.1]


def servo_x_matrix() -> List[SC.Coord]:
    # 90-deg side-by-side Ry(180): HORN DOWN (-Z), width 28.5 along X, tail 35.25 along -Y!
    # Z_horn = 71.0 -> Z_center = 91.9 (front=74.9, rear=108.9, idler=111.9)
    return [-1, 0, 0, "45.5 mm + xy_center_dist", 0, 1, 0, KY, 0, 0, -1, 91.9]


def _xy(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    # normal = -Y; use direction="negative" to extrude +Y
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    # normal = +X; use direction="negative" to extrude -X
    return {"origin": [ox, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _fin(cmds: List[SC.Cmd], auto: bool = True) -> None:
    cmds.append(SC.cmd("sketch.finish_auto_constrain" if auto else "sketch.finish"))


def _named_gear(name: str, **kwargs: Any) -> Tuple[List[SC.Cmd], List[str]]:
    gcmds = SC.build_spur_gear_cmds(name, **kwargs)
    fnames: List[str] = []
    for c in gcmds:
        if c["command"] == "solid.pattern.circular":
            c["params"]["name"] = f"{name}_TeethPattern"
        if c["command"] in ("sketch.create", "solid.extrude", "solid.pattern.circular"):
            nm = c["params"].get("name")
            if nm:
                fnames.append(nm)
    return gcmds, fnames


def build_var_c_xy_commands(
    *,
    standalone: bool = True,
    strip_refs: bool = True,
    as_components: bool = False,
    include_pockets: bool = True,
    include_fillets: bool = True,
) -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = []
    if standalone:
        cmds.extend([
            SC.cmd("file.new", name="VarC_XY_Mod"),
            SC.add_param("xy_gear_module", "0.8 mm", comment="Variant C fine-pitch quiet spur gear module"),
            SC.add_param("xy_motor_teeth", "38", unit="", comment="Variant C fine-pitch motor pinion teeth"),
            SC.add_param("xy_knob_teeth", "38", unit="", comment="Variant C fine-pitch knob gear teeth"),
            SC.add_param("xy_center_dist", "(xy_motor_teeth + xy_knob_teeth) * xy_gear_module / 2", comment="30.4 mm default"),
            SC.add_param("gear_face_width", "7 mm", comment="Low-profile 3D-printed fine-pitch gear face width"),
            SC.add_param("gear_backlash", "0.15 mm", comment="Fine-pitch 0.4 mm FDM tooth backlash"),
            SC.add_param("print_clearance", "0.25 mm", comment="0.4 mm FDM fit clearance"),
            SC.add_param("m3_hole_dia", "3.3 mm", comment="M3 clearance hole diameter"),
            SC.add_param("m3_tap_dia", "2.8 mm", comment="Direct thread-into-plastic M3 tap hole diameter"),
            # Insert static Tier-0 sibling references (same folder cad/parts/ -> zero ../)
            SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Ref_Stage_Y"),
            SC.insert_design(SC.PARTS_DIR / "00_stage_x_carriage.sc", name="Ref_Stage_X"),
            SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_XY_Knobs"),
            SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_Servo_Y", matrix=servo_y_matrix()),
            SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_Servo_X", matrix=servo_x_matrix(), reuse=True),
            SC.activate_component("root"),
        ])

    sy_y = "24.5 mm - xy_center_dist"                      # -5.9 mm at C=30.4
    sx_x = "45.5 mm + xy_center_dist"                      # +75.9 mm at C=30.4
    r_m_tip = "(xy_motor_teeth + 2) * xy_gear_module / 2"  # 16.0 mm at 38T @ m=0.8
    sy_front_v = "-76.0 mm + xy_center_dist"               # world Y = -51.5 mm ALWAYS

    # Sleek narrow 4.5 mm fairing walls (X_max = 75.9 + 19.75 = 95.65 mm -> 17.85 mm narrower than v1!)
    x_shroud_in = f"{sx_x} + 15.25 mm"     # 91.15 mm (+1.0 mm clear of Servo X X_max=90.15!)
    x_shroud_out = f"{sx_x} + 19.75 mm"    # 95.65 mm (4.5 mm sleek fairing wall)
    Y_SX_F0, Y_SX_F1 = -16.25, -11.75      # 4.5 mm front Servo X fairing wall (+1.0 mm clear of Servo X -10.75!)
    Y_SX_R0, Y_SX_R1 = 37.25, 41.75        # 4.5 mm rear Servo X fairing wall (+1.5 mm clear of Servo X +35.75!)
    VISE_YS = (-47.5, -24.0, 8.0)          # 100% clear of ALL vertical driver ports -> full 14 mm (5xD) thread depth!
    VISE_Z = 129.25

    def _begin(comp_name: str) -> None:
        cmds.append(SC.activate_component("root"))
        if as_components:
            cmds.append(SC.new_component(comp_name, activate=True))

    def _style(comp_name: str, body_name: str, color: List[int]) -> None:
        if as_components:
            cmds.append(SC.assign_appearance(components=[comp_name], color=color))
        else:
            cmds.append(SC.assign_appearance(bodies=[body_name], color=color))

    # ==========================================================================
    # PART 1: VarC_XY_Carrier (Sleek Organic Low-Profile Monocoque Shroud)
    # ==========================================================================
    BRK = "VarC_XY_Carrier"
    brk_feats: List[str] = []

    def _brk(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                brk_feats.append(nm)

    _begin("VarC_XY_Carrier")

    # 1a. Under-Stage Spine (Z=[125.5, 133.0], Y=[-51.5, +11.5], +4.25 mm clear of XY bearing bushing!)
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 133.0), name="VarC_Spine_Sk"))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[{"face": [44.0, -21.0, 133.0], "body": "Stage_Y_Table"}],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[30.5, -51.5], p1=[61.0, 11.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="7.5 mm", direction="negative", operation="new",
                body_name=BRK, name="VarC_Spine_Ext"))

    # 1b. Twin Bay 1 & Bay 2 Underside Registration Lugs (Z=[133, 144], 11 mm tall)
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 133.0), name="VarC_BayLugs_Sk"))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[
            {"face": [44.0, -35.0, 145.0], "body": "Stage_Y_Table"},
            {"face": [44.0, -5.0, 145.0], "body": "Stage_Y_Table"},
        ],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd(
        "sketch.rectangle.two_point",
        p0=["32.79 mm + print_clearance", "-47.2 mm + print_clearance"],
        p1=["55.70 mm - print_clearance", "-23.7 mm - print_clearance"],
    ))
    cmds.append(SC.cmd(
        "sketch.rectangle.two_point",
        p0=["32.79 mm + print_clearance", "-18.7 mm + print_clearance"],
        p1=["55.70 mm - print_clearance", "7.8 mm - print_clearance"],
    ))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="11 mm", direction="positive", operation="join",
                targets=[BRK], name="VarC_BayLugs_Ext"))

    # 1c. Organic Swept Top Bridge Deck (Z=[119.0, 125.5], +1.0 mm ABOVE Pinion Y Z=118, +10.1 mm ABOVE Servo X!)
    #     Clears Upper Y Collar & Ear (R_swept=19.58 -> X<=65.08, Y>=4.92) by +0.52 mm across ALL 360 deg!
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 125.5), name="VarC_TopDeck_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [30.5, -51.5],
        [65.6, -51.5],
        [65.6, Y_SX_F0],
        [x_shroud_out, Y_SX_F0],
        [x_shroud_out, Y_SX_R1],
        [65.6, Y_SX_R1],
        [65.6, 4.4],
        [61.0, 4.4],
        [61.0, -16.25],
        [30.5, -45.5],
    ], closed=True))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="6.5 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_TopDeck_Ext"))

    # Sculpted pill-shaped JST cable port right over Servo X JST headers
    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 125.5), name="VarC_JST_Window_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.rounded", p0=[-8.0, -20.5], p1=[10.5, -7.0], radius="3.5 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="7.5 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarC_JST_Window_Cut"))

    # 1d. Servo Y Sculpted Front Fairing Wall (Z=[107.1, 125.5]) + Servo Y Mount Plate (Z=[107.1, 110.4])
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 125.5), name="VarC_SY_FrontWall_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[30.5, -51.5], p1=[65.6, -45.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="18.4 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_SY_FrontWall_Ext"))

    # Servo Y Right Fairing Gusset (X=[60.5, 65.6], Y=[-51.5, -24.5], Z=[107.1, 125.5])
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 125.5), name="VarC_SY_RightCol_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[60.5, -51.5], p1=[65.6, -24.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="18.4 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_SY_RightCol_Ext"))

    # Servo Y Mount Plate (3.3 mm thick, Z=[107.1, 110.4], +0.6 mm below Pinion Y Z=111.0, X<=61.0 clear of Servo X 61.65!)
    _brk(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 107.1), name="VarC_SY_Plate_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [-18.0, sy_front_v],
        [20.1, sy_front_v],
        [20.1, -18.5],
        [15.25, -18.5],
        [15.25, 11.25],
        [14.0, 12.5],
        [8.0, 12.5],
        [8.0, 11.25],
        [-8.0, 11.25],
        [-8.0, 12.5],
        [-18.0, 12.5],
    ], closed=True))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                targets=[BRK], name="VarC_SY_Plate_Ext"))

    # Smooth Fridge_Bracket R4.0 scoop fillets BEFORE CenterWeb!
    if include_fillets:
        _brk(SC.fillet_edges(
            [[40.0, -45.5, 119.0], [45.0, -45.5, 110.4]],
            4.0, body=BRK, tangent_chain=False, fit="reduce", name="VarC_FrontWall_ScoopFillets",
        ))

    # Center Longitudinal Spine Web (6.5 mm thick, X=[42.25, 48.75], Z=[110.4, 125.5], clear of Pinion Y!)
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 125.5), name="VarC_SY_CenterWeb_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[42.25, -45.5], p1=[48.75, f"{sy_y} - ({r_m_tip}) - 2.5 mm"]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="15.1 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_SY_CenterWeb_Ext"))

    # Servo Y Left L-Beam Fairing Rib (Z=[101.0, 110.4], +1.0 mm clear of Servo Y X=31.25, +2.0 mm clear of Condenser!)
    _brk(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 110.4), name="VarC_SY_LeftRib_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-18.0, sy_front_v], p1=[-15.25, 12.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="9.4 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_SY_LeftRib_Ext"))

    # Servo Y Horn Slot + 4x M2.5 +-1.0 Radial Backlash Slots
    _brk(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 110.4), name="VarC_SY_Slots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[0.0, -1.0], p1=[0.0, 1.0], width="21.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-11.0, 7.0], p1=[-11.0, 9.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[11.0, 7.0], p1=[11.0, 9.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-11.0, -33.0], p1=[-11.0, -31.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[11.0, -33.0], p1=[11.0, -31.0], width="2.8 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="5 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarC_SY_Slots_Cut"))

    # GATE 3 HEX-DRIVER ACCESS: 4x d6.4 vertical pass-through holes + d21.6 Pinion Y M2 access port!
    _brk(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 145.0), name="VarC_SY_DriverPorts_Sk"))
    for dx, dy in ((-11.0, 8.0), (11.0, 8.0), (-11.0, -32.0), (11.0, -32.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[dx, dy], diameter="6.4 mm"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="21.6 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="27 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarC_SY_DriverPorts_Cut"))

    # 1e. Sleek 4.5 mm Aerodynamic Servo X Monocoque Fairing (X_max = 95.65 mm!)
    #     Outer right fairing uses smoothly rounded YZ silhouette (`R5.0` bottom corners!)
    _brk(SC.cmd("sketch.create", plane=_yz(x_shroud_out, 0, 0), name="VarC_SX_OuterWall_Sk"))
    cmds.extend(SC.rounded_polygon_cmds(
        [[Y_SX_F0, 71.6], [Y_SX_R1, 71.6], [Y_SX_R1, 125.5], [Y_SX_F0, 125.5]],
        radii=[5.0, 5.0, 0.0, 0.0],
        constrain=True,
    ))
    cmds.append(SC.cmd("sketch.finish"))
    _brk(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_SX_OuterWall_Ext"))

    #     Front Servo X Fairing Wall (Y=[-16.25, -11.75], Z=[71.6, 125.5])
    _brk(SC.cmd("sketch.create", plane=_xz(0, Y_SX_F0, 0), name="VarC_SX_FrontWall_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[65.6, 71.6], p1=[x_shroud_out, 125.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_SX_FrontWall_Ext"))

    #     Rear Servo X Fairing Wall (Y=[37.25, 41.75], Z=[71.6, 125.5])
    _brk(SC.cmd("sketch.create", plane=_xz(0, Y_SX_R0, 0), name="VarC_SX_RearWall_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[65.6, 71.6], p1=[x_shroud_out, 125.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_SX_RearWall_Ext"))

    #     Servo X Bottom Mount Plate (3.3 mm thick, Z=[71.6, 74.9], +0.6 mm above Pinion X Z=71.0!)
    #     Inner edge at sx_x - 14.0 = 61.90 -> +0.75 mm clear of Lower X Collar (R_swept = 15.65) across ALL 360 deg!
    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 71.6), name="VarC_SX_Plate_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-14.0, Y_SX_F0 - KY], p1=[19.75, Y_SX_R1 - KY]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                targets=[BRK], name="VarC_SX_Plate_Ext"))

    #     Forward Tail Downward Stiffener Flange (Z=[66.6, 71.6], 5.0 mm deep, inset 3.25 mm for clean bottom fairing edge!)
    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 71.6), name="VarC_SX_TailRib_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-14.0, Y_SX_F0 - KY], p1=[16.5, f"-({r_m_tip}) - 2.5 mm"]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="5.0 mm", direction="negative", operation="join",
                targets=[BRK], name="VarC_SX_TailRib_Ext"))

    #     Servo X Horn Slot + 4x M2.5 +-1.0 Radial Backlash Slots + 6.4 mm Wide Gate-3 Tail Counterbores!
    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 74.9), name="VarC_SX_Slots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-1.0, 0.0], p1=[1.0, 0.0], width="21.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-12.0, 8.0], p1=[-10.0, 8.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[10.0, 8.0], p1=[12.0, 8.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-12.0, -32.0], p1=[-10.0, -32.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[10.0, -32.0], p1=[12.0, -32.0], width="2.8 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="10 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarC_SX_Slots_Cut"))

    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 66.6), name="VarC_SX_TailCB_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-12.0, -32.0], p1=[-10.0, -32.0], width="6.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[10.0, -32.0], p1=[12.0, -32.0], width="6.4 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="5.0 mm", direction="positive", operation="cut",
                targets=[BRK], name="VarC_SX_TailCB_Cut"))

    # 1f. Gate 4 Semicircular UpperY_Gear Drop-In Relief Notch in Spine (R=16.8 mm around (45.5, 24.5))
    #     Allows Carrier sub-assembly to lift straight UP +Z 14 mm into Stage Bays past installed UpperY_Gear!
    _brk(SC.cmd("sketch.create", plane=_xy(KX, KY, 133.0), name="VarC_Spine_GearNotch_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="33.6 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="7.5 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarC_Spine_GearNotch_Cut"))

    # 1f2. 3x Direct-Tap m3_tap_dia (12 mm deep = 4.3xD!) Horizontal Corner-Wrap Clamp Holes in Spine
    _brk(SC.cmd("sketch.create", plane=_yz(61.0, 0, 0), name="VarC_Spine_M3Tap_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="m3_tap_dia"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="12 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarC_Spine_M3Tap_Cut"))

    # 1g. Sleek `Fridge_Bracket.step` Organic Recessed Truss Pockets (R4.0 corners + R1.3 floor fillets + 0.7 mm rim chamfers!)
    if include_pockets:
        p_outer = _yz(x_shroud_out, 0, 0)
        # Twin sweeping teardrop-triangular truss pockets separated by a graceful diagonal rib!
        tri_a = [[-10.0, 79.0], [32.0, 79.0], [-10.0, 114.5]]
        tri_b = [[35.5, 85.0], [35.5, 119.0], [-3.5, 119.0]]
        for pname, tpts in (("VarC_OuterPocketA", tri_a), ("VarC_OuterPocketB", tri_b)):
            _brk(SC.cmd("sketch.create", plane=p_outer, name=f"{pname}_Sk"))
            cmds.extend(SC.rounded_polygon_cmds(tpts, radii=4.0, constrain=True))
            cmds.append(SC.cmd("sketch.finish"))
            _brk(SC.cmd("solid.extrude", distance="2.0 mm", direction="negative", operation="cut",
                        targets=[BRK], name=f"{pname}_Cut"))
        if include_fillets:
            _brk(SC.fillet_edges(
                [[93.65, 11.0, 79.0], [93.65, 16.0, 119.0]],
                1.3, body=BRK, tangent_chain=True, fit="reduce", name="VarC_OuterPocket_FloorFillets",
            ))
            _brk(SC.chamfer_edges(
                [[95.65, 11.0, 79.0], [95.65, 16.0, 119.0]],
                0.7, body=BRK, tangent_chain=True, name="VarC_OuterPocket_RimChamfers",
            ))

        # Sculpted pill pocket on Rear Fairing Wall (Y = Y_SX_R1 = 41.75)
        p_rear = _xz(0, Y_SX_R1, 0)
        rear_poly = [[70.0, 80.5], [89.5, 80.5], [89.5, 115.0], [70.0, 115.0]]
        _brk(SC.cmd("sketch.create", plane=p_rear, name="VarC_RearPocket_Sk"))
        cmds.extend(SC.rounded_polygon_cmds(rear_poly, radii=4.5, constrain=True))
        cmds.append(SC.cmd("sketch.finish"))
        _brk(SC.cmd("solid.extrude", distance="2.0 mm", direction="positive", operation="cut",
                    targets=[BRK], name="VarC_RearPocket_Cut"))
        if include_fillets:
            _brk(SC.fillet_edges([[80.0, Y_SX_R1 - 2.0, 80.5]], 1.3, body=BRK, tangent_chain=True, fit="reduce", name="VarC_RearPocket_FloorFillet"))
            _brk(SC.chamfer_edges([[80.0, Y_SX_R1, 80.5]], 0.7, body=BRK, tangent_chain=True, name="VarC_RearPocket_RimChamfer"))

        # Sleek pill pocket on Front Servo Y Fairing Wall (Y = -51.5)
        p_front = _xz(0, -51.5, 0)
        front_poly = [[35.5, 112.0], [59.5, 112.0], [59.5, 121.5], [35.5, 121.5]]
        _brk(SC.cmd("sketch.create", plane=p_front, name="VarC_FrontPocket_Sk"))
        cmds.extend(SC.rounded_polygon_cmds(front_poly, radii=3.2, constrain=True))
        cmds.append(SC.cmd("sketch.finish"))
        _brk(SC.cmd("solid.extrude", distance="2.0 mm", direction="negative", operation="cut",
                    targets=[BRK], name="VarC_FrontPocket_Cut"))
        if include_fillets:
            _brk(SC.fillet_edges([[47.5, -49.5, 112.0]], 1.1, body=BRK, tangent_chain=True, fit="reduce", name="VarC_FrontPocket_FloorFillet"))
            _brk(SC.chamfer_edges([[47.5, -51.5, 112.0]], 0.6, body=BRK, tangent_chain=True, name="VarC_FrontPocket_RimChamfer"))

    # 1h. Generous Organic Continuous Fillets (R5.0 vertical fairing blends, R3.5 internal scoops, R2.2 outer perimeter!)
    if include_fillets:
        _brk(SC.fillet_edges(
            [
                [91.15, 12.0, 119.0],
                [77.5, Y_SX_R0, 119.0],
                [77.5, Y_SX_F1, 119.0],
            ],
            3.5, body=BRK, tangent_chain=False, fit="reduce", name="VarC_TopDeck_InternalFillets",
        ))
        _brk(SC.fillet_edges(
            [
                [91.15, 12.0, 74.9],
                [77.5, Y_SX_R0, 74.9],
                [77.5, Y_SX_F1, 74.9],
            ],
            0.9, body=BRK, tangent_chain=False, fit="reduce", name="VarC_SX_PlateRootFillets",
        ))
        # Large R4.0 organic fairing vertical corners (gives Variant C its unmistakably sleek rounded look!)
        _brk(SC.fillet_edges(
            [
                [95.65, Y_SX_F0, 98.0],
                [95.65, Y_SX_R1, 98.0],
                [65.6, Y_SX_R1, 98.0],
            ],
            4.0, body=BRK, tangent_chain=False, fit="reduce", name="VarC_Fairing_VertFillets",
        ))
        # Continuous ergonomic perimeter fillets (R2.0 mm — ZERO sharp exposed corners!)
        _brk(SC.fillet_edges(
            [
                [30.5, -51.5, 129.25],
                [30.5, 11.5, 129.25],
                [61.0, -51.5, 129.25],
                [61.0, 11.5, 129.25],
                [95.65, 12.0, 125.5],
                [77.5, Y_SX_R1, 125.5],
                [77.5, Y_SX_F0, 125.5],
                [95.65, 12.0, 71.6],
                [77.5, Y_SX_R1, 71.6],
                [27.5, -51.5, 105.0],
                [27.5, 6.0, 105.0],
            ],
            2.0, body=BRK, tangent_chain=False, fit="reduce", name="VarC_Carrier_ExternalFillets",
        ))
        _brk(SC.chamfer_edges(
            [
                [44.0, -46.95, 144.0],
                [44.0, -23.95, 144.0],
                [44.0, -18.45, 144.0],
                [44.0, 7.55, 144.0],
            ],
            1.0, body=BRK, tangent_chain=False, name="VarC_BayLug_LeadChamfers",
        ))

    _style("VarC_XY_Carrier", BRK, COLOR_GUNMETAL)
    cmds.append(SC.group_timeline("VarC Sleek Monocoque Carrier", features=brk_feats))

    # ==========================================================================
    # PART 2: VarC_XY_CornerWrap_Clamp (Ultra-Slim 5.5 mm Side Jaw + Front-Right Corner Wrap + 2.5 mm Flush Hook!)
    # ==========================================================================
    CLAMP = "VarC_XY_CornerWrap_Clamp"
    cl_feats: List[str] = []

    def _cl(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                cl_feats.append(nm)

    _begin("VarC_XY_CornerWrap_Clamp")

    # 2a. Ultra-slim 5.5 mm vertical side jaw stopping at Z=149.5 (-0.5 mm BELOW Stage X spring finger Z=150.0!)
    _cl(SC.cmd("sketch.create", plane=_xy(0, 0, 125.75), name="VarC_Clamp_Jaw_Sk"))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[{"face": [61.0, -20.0, 140.0], "body": "Stage_Y_Table"}],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd(
        "sketch.rectangle.two_point",
        p0=["61 mm + print_clearance", -58.5],
        p1=["66.5 mm + print_clearance", 11.5],
    ))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="23.75 mm", direction="positive", operation="new",
               body_name=CLAMP, name="VarC_Clamp_Jaw_Ext"))

    # 2a2. Dual Hook Riser Pillars (Z=[149.5, 150.25], leaving Y=[-38.5, -26.5] recessed to Z=149.5 for spring finger!)
    _cl(SC.cmd("sketch.create", plane=_xy(0, 0, 149.5), name="VarC_Clamp_HookRisers_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["61 mm + print_clearance", -58.5], p1=["66.5 mm + print_clearance", -38.5]))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["61 mm + print_clearance", -26.5], p1=["66.5 mm + print_clearance", 11.5]))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="0.75 mm", direction="positive", operation="join",
               targets=[CLAMP], name="VarC_Clamp_HookRisers_Ext"))

    # 2b. Front-Right Corner Wrap Return Lip (X=[48.0, 66.75], Y=[-58.5, -55.75], Z=[133.25, 150.25])
    #     Gives 3-axis positive corner registration against Stage_Y_Table front face Y=-55.5 (+0.25 mm clearance)!
    _cl(SC.cmd("sketch.create", plane=_xy(0, 0, 133.25), name="VarC_Clamp_FrontWrap_Sk"))
    cmds.append(SC.cmd(
        "sketch.rectangle.two_point",
        p0=[48.0, -58.5],
        p1=["66.5 mm + print_clearance", "-55.5 mm - print_clearance"],
    ))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="17.0 mm", direction="positive", operation="join",
               targets=[CLAMP], name="VarC_Clamp_FrontWrap_Ext"))

    # 2c. Ultra-Low-Profile 2.5 mm Flush Over-Stage Top Hooks (Z=[150.25, 152.75])
    #     Front corner hook wraps X=[48.0, 66.75], Y=[-58.5, -38.5]; Mid hook X=[55.0, 66.75], Y=[-26.5, +11.5]!
    #     12.0 mm notch Y=[-38.5, -26.5] stays 100% OPEN for Stage_X_Carriage spring finger across dX=0..+60 mm!
    _cl(SC.cmd("sketch.create", plane=_xy(0, 0, 150.25), name="VarC_Clamp_TopHooks_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[48.0, -58.5], p1=["66.5 mm + print_clearance", -38.5]))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[55.0, -26.5], p1=["66.5 mm + print_clearance", 11.5]))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="2.5 mm", direction="positive", operation="join",
               targets=[CLAMP], name="VarC_Clamp_TopHooks_Ext"))

    # 2d. 3x Counterbored m3_hole_dia horizontal bolts (100% unobstructed +X hex-driver access!)
    _cl(SC.cmd("sketch.create", plane=_yz("66.5 mm + print_clearance", 0, 0), name="VarC_Clamp_M3_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="m3_hole_dia"))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="8 mm", direction="negative", operation="cut",
               targets=[CLAMP], name="VarC_Clamp_M3_Cut"))

    _cl(SC.cmd("sketch.create", plane=_yz("66.5 mm + print_clearance", 0, 0), name="VarC_Clamp_CB_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="5.8 mm"))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="2.7 mm", direction="negative", operation="cut",
               targets=[CLAMP], name="VarC_Clamp_CB_Cut"))

    # 2e. Recessed pill weight-relief pocket on outer clamp wall + organic fillets & low-profile hook bevels!
    if include_pockets:
        p_cl = _yz("66.5 mm + print_clearance", 0, 0)
        _cl(SC.cmd("sketch.create", plane=p_cl, name="VarC_Clamp_ReliefPocket_Sk"))
        cmds.extend(SC.rounded_polygon_cmds([[-51.5, 137.0], [7.0, 137.0], [7.0, 146.5], [-51.5, 146.5]], radii=3.5, constrain=True))
        cmds.append(SC.cmd("sketch.finish"))
        _cl(SC.cmd("solid.extrude", distance="1.8 mm", direction="negative", operation="cut",
                   targets=[CLAMP], name="VarC_Clamp_ReliefPocket_Cut"))
        if include_fillets:
            _cl(SC.fillet_edges([[64.95, -20.0, 137.0]], 0.9, body=CLAMP, tangent_chain=True, fit="reduce", name="VarC_Clamp_PocketFloorFillet"))
            _cl(SC.chamfer_edges([[66.75, -20.0, 137.0]], 0.5, body=CLAMP, tangent_chain=True, name="VarC_Clamp_PocketRimChamfer"))

    if include_fillets:
        _cl(SC.fillet_edges(
            [[66.75, -58.5, 138.0], [66.75, 11.5, 138.0], [48.0, -58.5, 141.0]],
            2.0, body=CLAMP, tangent_chain=False, fit="reduce", name="VarC_Clamp_VertFillets",
        ))
        _cl(SC.fillet_edges(
            [[66.75, -48.0, 152.75], [66.75, -8.0, 152.75]],
            1.0, body=CLAMP, tangent_chain=False, fit="reduce", name="VarC_Clamp_TopOuterFillets",
        ))
        _cl(SC.chamfer_edges(
            [
                [48.0, -48.0, 152.75],
                [55.0, -8.0, 152.75],
                [60.0, -38.5, 152.75],
                [60.0, -26.5, 152.75],
            ],
            0.7, body=CLAMP, tangent_chain=False, name="VarC_Clamp_HookBevels",
        ))

    _style("VarC_XY_CornerWrap_Clamp", CLAMP, COLOR_GUNMETAL)
    cmds.append(SC.group_timeline("VarC Corner-Wrap Flush Clamp", features=cl_feats))

    # ==========================================================================
    # PART 3: VarC_XY_UpperY_Gear (Fine-Pitch 38T @ m=0.8, Z=[111, 118] + Collar-on-Top Z=[118, 124.8])
    # ==========================================================================
    UGEAR = "VarC_XY_UpperY_Gear"
    ug_feats: List[str] = []

    def _ug(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                ug_feats.append(nm)

    _begin("VarC_XY_UpperY_Gear")

    gcmds, gf = _named_gear(
        "VarC_UpperY_Gear",
        module_expr="xy_gear_module",
        teeth_expr="xy_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, KY, 111.0],
        axis="+Z",
        rotation_deg_expr="90",
        operation="new",
        body_name=UGEAR,
    )
    cmds.extend(gcmds)
    ug_feats.extend(gf)

    # Top Split Pinch Collar (Z=[118.0, 124.6], OD=28.6 mm, total height 13.6 mm -> clears Frame 52.21 on Gate 4 drop!)
    # Pinch ear offset to X_local=-15.6, Y_local=-7.5 -> Gate 3 d6.7 hex-driver clears Collar, Knob, Pinion Y, Spine, AND Condenser!
    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 118.0), name="VarC_UpperY_Collar_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="28.6 mm"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="6.6 mm", direction="positive", operation="join",
               targets=[UGEAR], name="VarC_UpperY_Collar_Ext"))

    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 118.0), name="VarC_UpperY_Ear_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.rounded", p0=[-18.2, -7.5], p1=[-10.5, 9.0], radius="2.2 mm"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="6.6 mm", direction="positive", operation="join",
               targets=[UGEAR], name="VarC_UpperY_Ear_Ext"))

    # Two-stage exact knob bore (+0.125 mm radial clearance matching 00_xy_knobs.sc!)
    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 124.6), name="VarC_UpperY_BoreTop_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.5 mm + print_clearance"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="3.1 mm", direction="negative", operation="cut",
               targets=[UGEAR], name="VarC_UpperY_BoreTop_Cut"))

    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 121.5), name="VarC_UpperY_BoreTaper_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.5 mm + print_clearance"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="10.5 mm", direction="negative", taper="-3.5 deg",
               operation="cut", targets=[UGEAR], name="VarC_UpperY_BoreTaper_Cut"))

    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 124.6), name="VarC_UpperY_Slot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-19.0, -0.75], p1=[-10.0, 0.75]))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="6.2 mm", direction="negative", operation="cut",
               targets=[UGEAR], name="VarC_UpperY_Slot_Cut"))

    _ug(SC.cmd("sketch.create", plane=_xz(KX, KY - 7.5, 0), name="VarC_UpperY_M3Clr_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-15.6, 121.5], diameter="m3_hole_dia"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="7.2 mm", direction="negative", operation="cut",
               targets=[UGEAR], name="VarC_UpperY_M3Clr_Cut"))

    _ug(SC.cmd("sketch.create", plane=_xz(KX, KY + 0.75, 0), name="VarC_UpperY_M3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-15.6, 121.5], diameter="m3_tap_dia"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="8.3 mm", direction="negative", operation="cut",
               targets=[UGEAR], name="VarC_UpperY_M3Tap_Cut"))

    if include_fillets:
        _ug(SC.chamfer_edges(
            [[KX + 14.3, KY, 124.6], [KX + 12.375, KY, 124.6]],
            0.7, body=UGEAR, tangent_chain=False, name="VarC_UpperY_RimChamfers",
        ))

    _style("VarC_XY_UpperY_Gear", UGEAR, COLOR_COPPER_BRONZE)
    cmds.append(SC.group_timeline("VarC Fine-Pitch Upper Y Gear", features=ug_feats))

    # ==========================================================================
    # PART 4: VarC_XY_LowerX_Gear (Fine-Pitch 38T @ m=0.8, Z=[64, 71] + Ultra-Compact Collar Z=[71, 77.2], height=13.2 mm!)
    #         Ear on -X side facing +Y REAR (X_local=-11.6, Y_local=+6.5, Z=74.5) -> 100% open Gate 3 + +0.50 mm 360-deg Servo X gap!
    # ==========================================================================
    LGEAR = "VarC_XY_LowerX_Gear"
    lg_feats: List[str] = []

    def _lg(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                lg_feats.append(nm)

    _begin("VarC_XY_LowerX_Gear")

    gcmds, gf = _named_gear(
        "VarC_LowerX_Gear",
        module_expr="xy_gear_module",
        teeth_expr="xy_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, KY, 64.0],
        axis="+Z",
        rotation_deg_expr="0",
        operation="new",
        body_name=LGEAR,
    )
    cmds.extend(gcmds)
    lg_feats.extend(gf)

    # Ultra-compact Split Collar above gear (Z=[71.0, 77.2], OD=21.0 mm, ear x in [-14.0, -7.5], y in [-8.5, +6.5] -> R_swept=15.65 mm!)
    _lg(SC.cmd("sketch.create", plane=_xy(KX, KY, 71.0), name="VarC_LowerX_Collar_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="21.0 mm"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="6.2 mm", direction="positive", operation="join",
               targets=[LGEAR], name="VarC_LowerX_Collar_Ext"))

    _lg(SC.cmd("sketch.create", plane=_xy(KX, KY, 71.0), name="VarC_LowerX_Ear_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.rounded", p0=[-14.0, -8.5], p1=[-7.5, 6.5], radius="2.0 mm"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="6.2 mm", direction="positive", operation="join",
               targets=[LGEAR], name="VarC_LowerX_Ear_Ext"))

    # Exact 2.9 deg tapered bore matching Lower_X_Knob (Z=[64.0, 77.2], +0.156 mm radial clearance everywhere!)
    _lg(SC.cmd("sketch.create", plane=_xy(KX, KY, 77.2), name="VarC_LowerX_BoreTaper_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="15.52 mm + print_clearance"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="13.2 mm", direction="negative", taper="-2.9 deg",
               operation="cut", targets=[LGEAR], name="VarC_LowerX_BoreTaper_Cut"))

    _lg(SC.cmd("sketch.create", plane=_xy(KX, KY, 77.2), name="VarC_LowerX_Slot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-15.0, -0.75], p1=[-6.0, 0.75]))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="5.8 mm", direction="negative", operation="cut",
               targets=[LGEAR], name="VarC_LowerX_Slot_Cut"))

    # Tangential M3 Pinch Bolt entering from +Y (REAR) at X=KX-11.6=33.9, Y=KY+6.5=31.0, Z=74.5 (direction="positive" -> -Y!)
    _lg(SC.cmd("sketch.create", plane=_xz(KX, KY + 6.5, 0), name="VarC_LowerX_M3Clr_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-11.6, 74.5], diameter="m3_hole_dia"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="6.0 mm", direction="positive", operation="cut",
               targets=[LGEAR], name="VarC_LowerX_M3Clr_Cut"))

    _lg(SC.cmd("sketch.create", plane=_xz(KX, KY - 0.75, 0), name="VarC_LowerX_M3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-11.6, 74.5], diameter="m3_tap_dia"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="7.8 mm", direction="positive", operation="cut",
               targets=[LGEAR], name="VarC_LowerX_M3Tap_Cut"))

    if include_fillets:
        _lg(SC.chamfer_edges(
            [[KX + 10.5, KY, 77.2], [KX + 7.885, KY, 77.2]],
            0.7, body=LGEAR, tangent_chain=False, name="VarC_LowerX_RimChamfers",
        ))

    _style("VarC_XY_LowerX_Gear", LGEAR, COLOR_COPPER_BRONZE)
    cmds.append(SC.group_timeline("VarC Fine-Pitch Lower X Gear", features=lg_feats))

    # ==========================================================================
    # PART 5: VarC_XY_Pinion_Y & VarC_XY_Pinion_X (Flat 7 mm 38T @ m=0.8 Direct XL430 Horn Mount)
    # ==========================================================================
    PIN_Y, PIN_X = "VarC_XY_Pinion_Y", "VarC_XY_Pinion_X"
    pin_feats: List[str] = []

    def _pin(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                pin_feats.append(nm)

    _begin("VarC_XY_Pinion_Y")
    gcmds, gf = _named_gear(
        "VarC_PinionY",
        module_expr="xy_gear_module",
        teeth_expr="xy_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, sy_y, 111.0],
        axis="+Z",
        rotation_deg_expr="90 + 180 / xy_motor_teeth",
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=PIN_Y,
    )
    cmds.extend(gcmds)
    pin_feats.extend(gf)

    _pin(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 111.0), name="VarC_PinionY_M2_Sk"))
    for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="2.3 mm"))
    _fin(cmds)
    _pin(SC.cmd("solid.extrude", distance="gear_face_width", direction="positive", operation="cut",
                targets=[PIN_Y], name="VarC_PinionY_M2_Cut"))

    _pin(SC.cmd("sketch.create", plane=_xy(KX, sy_y, "111 mm + gear_face_width"), name="VarC_PinionY_CB_Sk"))
    for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="4.4 mm"))
    _fin(cmds)
    _pin(SC.cmd("solid.extrude", distance="2.0 mm", direction="negative", operation="cut",
                targets=[PIN_Y], name="VarC_PinionY_CB_Cut"))

    if include_fillets:
        _pin(SC.fillet_edges(
            [[KX + 4.25, KY - 30.4, 118.0], [KX + 4.25, KY - 30.4, 111.0]],
            0.5, body=PIN_Y, tangent_chain=False, fit="reduce", name="VarC_PinionY_BoreFillets",
        ))
    _style("VarC_XY_Pinion_Y", PIN_Y, COLOR_EMERALD_TEAL)

    _begin("VarC_XY_Pinion_X")
    gcmds, gf = _named_gear(
        "VarC_PinionX",
        module_expr="xy_gear_module",
        teeth_expr="xy_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[sx_x, KY, 71.0],
        axis="-Z",
        rotation_deg_expr="180 + 180 / xy_motor_teeth",
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=PIN_X,
    )
    cmds.extend(gcmds)
    pin_feats.extend(gf)

    _pin(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 71.0), name="VarC_PinionX_M2_Sk"))
    for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="2.3 mm"))
    _fin(cmds)
    _pin(SC.cmd("solid.extrude", distance="gear_face_width", direction="negative", operation="cut",
                targets=[PIN_X], name="VarC_PinionX_M2_Cut"))

    _pin(SC.cmd("sketch.create", plane=_xy(sx_x, KY, "71 mm - gear_face_width"), name="VarC_PinionX_CB_Sk"))
    for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="4.4 mm"))
    _fin(cmds)
    _pin(SC.cmd("solid.extrude", distance="2.0 mm", direction="positive", operation="cut",
                targets=[PIN_X], name="VarC_PinionX_CB_Cut"))

    if include_fillets:
        _pin(SC.fillet_edges(
            [[KX + 30.4 + 4.25, KY, 64.0], [KX + 30.4 + 4.25, KY, 71.0]],
            0.5, body=PIN_X, tangent_chain=False, fit="reduce", name="VarC_PinionX_BoreFillets",
        ))
    _style("VarC_XY_Pinion_X", PIN_X, COLOR_EMERALD_TEAL)
    cmds.append(SC.group_timeline("VarC Fine-Pitch Motor Pinions", features=pin_feats))

    # ==========================================================================
    # FINAL FEATURE (strict solidcraft-bottom-up/SKILL.md): Strip ALL Ref_* bodies!
    # ==========================================================================
    cmds.append(SC.activate_component("root"))
    if standalone and strip_refs:
        cmds.append(SC.remove_bodies([
            "Stage_Y_Table",
            "Stage_X_Carriage",
            "Upper_Y_Knob",
            "Lower_X_Knob",
            "XL430_W250_T",
            "XL430_W250_T (Ref_Servo_X)",
        ]))

    return cmds


def _snap(sc_path: Path, out_png: Path, cam: Dict[str, Any]) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([
        SC.SC_EXE, "snapshot", str(sc_path), "--out", str(out_png),
        "--width", "1280", "--height", "960", "--camera", json.dumps(cam),
        "--no-grid", "--no-axes", "--quality", "fine",
    ], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    print(f"  [SHOT] {out_png}")


def main() -> None:
    print("=== Building Variant C (`cad/parts/01_var_c_xy.sc`) — Sleek Low-Profile Fine-Pitch (m=0.8 mm) ===")
    tmp_ctx = SC.PARTS_DIR / "_tmp_var_c_ctx.sc"
    res_ctx = SC.run_script(
        build_var_c_xy_commands(standalone=True, strip_refs=False),
        save_file=tmp_ctx,
        param_check="strict",
    )
    ctx_bodies = res_ctx.get("bodies", [])
    print(f"Context build OK! Total bodies (with refs): {len(ctx_bodies)}")
    for b in ctx_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:32s} closed={b['closed']} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    ref_body_names = [b["name"] for b in ctx_bodies if not b["name"].startswith("VarC_")]
    print("Ref bodies to strip:", ref_body_names)

    # Check exact B-Rep interference (38:38 default, 34:42 torque swap, 40:36 speed swap, and dX=+60 mm!)
    int38 = SC.run_script([SC.cmd("inspect.interference", budget_s=60)], in_file=tmp_ctx, param_check="strict", results=True)
    hits38 = (int38[-1] if isinstance(int38, list) else int38.get("results", [{}])[-1]).get("overlaps", [])
    hits38 = [p for p in hits38 if float(p.get("volume_mm3", 0)) >= 0.05]
    print(f"[38:38] Context Overlaps: {len(hits38)} {[(p['a'], p['b'], round(p.get('volume_mm3',0),3)) for p in hits38]}")

    int34 = SC.run_script(
        [SC.cmd("inspect.interference", budget_s=60)],
        in_file=tmp_ctx,
        params={"xy_motor_teeth": "34", "xy_knob_teeth": "42"},
        param_check="strict",
        results=True,
    )
    hits34 = [p for p in (int34[-1] if isinstance(int34, list) else int34.get("results", [{}])[-1]).get("overlaps", []) if float(p.get("volume_mm3", 0)) >= 0.05]
    print(f"[34:42] Context Overlaps: {len(hits34)} {[(p['a'], p['b'], round(p.get('volume_mm3',0),3)) for p in hits34]}")

    int_dx60 = SC.run_script(
        [
            SC.move_occurrence("Ref_Stage_X", translate=[60.0, 0.0, 0.0], space="world", move_grounded=True),
            SC.cmd("inspect.interference", budget_s=60),
        ],
        in_file=tmp_ctx,
        param_check="strict",
        results=True,
    )
    hits_dx60 = [p for p in (int_dx60[-1] if isinstance(int_dx60, list) else int_dx60.get("results", [{}])[-1]).get("overlaps", []) if float(p.get("volume_mm3", 0)) >= 0.05]
    print(f"[dX=+60] Corner-Wrap Hook Overlaps: {len(hits_dx60)} {[(p['a'], p['b'], round(p.get('volume_mm3',0),3)) for p in hits_dx60]}")

    # Capture crisp snapshots with context + isolated parts
    _snap(tmp_ctx, SHOT_DIR / "var_c_right_iso.png", {"target": [64.0, -2.0, 112.0], "yaw": -0.85, "pitch": 0.30, "distance": 210.0})
    _snap(tmp_ctx, SHOT_DIR / "var_c_rear_iso.png", {"target": [66.0, 12.0, 112.0], "yaw": -2.25, "pitch": 0.25, "distance": 205.0})
    _snap(tmp_ctx, SHOT_DIR / "var_c_under_gears.png", {"target": [60.0, 5.0, 96.0], "yaw": -1.10, "pitch": -0.55, "distance": 195.0})

    # Build FINAL clean `cad/parts/01_var_c_xy.sc` with exact Ref_* removal!
    final_cmds = build_var_c_xy_commands(standalone=True, strip_refs=False)
    final_cmds.append(SC.remove_bodies(ref_body_names))
    res_fin = SC.run_script(final_cmds, save_file=OUT_SC, param_check="strict")
    fin_bodies = res_fin.get("bodies", [])
    print(f"\nSaved CLEAN `{OUT_SC}` OK! Surviving bodies: {len(fin_bodies)} (ZERO leaked Ref_* bodies!)")
    for b in fin_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:28s} closed={b['closed']} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    _snap(OUT_SC, SHOT_DIR / "var_c_parts_only.png", {"target": [62.0, -4.0, 112.0], "yaw": -0.75, "pitch": 0.35, "distance": 185.0})
    tmp_ctx.unlink(missing_ok=True)

    assert len(fin_bodies) == 6 and all(b["name"].startswith("VarC_") and b["closed"] for b in fin_bodies)

    # Write Gate 1-5 verification manifest matching `scripts/sc_verify_design.py` schema!
    manifest = {
        "name": "Variant C — Sleek Low-Profile Fine-Pitch (m=0.8 mm, 38T:38T) XY",
        "part_file": "cad/parts/01_var_c_xy.sc",
        "context_inserts": [
            {
                "path": "cad/parts/00_xl430_w250_t.sc",
                "name": "Ctx_Servo_Y",
                "matrix": [1, 0, 0, 45.5, 0, 1, 0, -5.9, 0, 0, 1, 90.1],
            },
            {
                "path": "cad/parts/00_xl430_w250_t.sc",
                "name": "Ctx_Servo_X",
                "matrix": [-1, 0, 0, 75.9, 0, 1, 0, 24.5, 0, 0, -1, 91.9],
            },
        ],
        "mod_bodies": [
            "VarC_XY_Carrier",
            "VarC_XY_CornerWrap_Clamp",
            "VarC_XY_UpperY_Gear",
            "VarC_XY_LowerX_Gear",
            "VarC_XY_Pinion_Y",
            "VarC_XY_Pinion_X",
            "XL430_W250_T",
        ],
        "printed_bodies": [
            "VarC_XY_Carrier",
            "VarC_XY_CornerWrap_Clamp",
            "VarC_XY_UpperY_Gear",
            "VarC_XY_LowerX_Gear",
            "VarC_XY_Pinion_Y",
            "VarC_XY_Pinion_X",
        ],
        "ignore_pairs": [],
        "slew": {
            "stage_x_bodies": ["Stage_X_Carriage"],
            "stage_x_travels": [0.0, 60.0],
            "stage_yz_bodies": [
                "VarC_XY_Carrier",
                "VarC_XY_CornerWrap_Clamp",
                "VarC_XY_UpperY_Gear",
                "VarC_XY_LowerX_Gear",
                "VarC_XY_Pinion_Y",
                "VarC_XY_Pinion_X",
                "XL430_W250_T",
            ],
            "stage_yz_corners": [[-15.0, -7.0], [-15.0, 4.5], [15.0, -7.0], [15.0, 4.5]],
            "rotating_gears": [
                {
                    "name": "VarC_UpperY_Gear",
                    "body": "VarC_XY_UpperY_Gear",
                    "origin": [KX, KY, 114.5],
                    "axis": [0, 0, 1],
                    "clamped_knob": "Upper_Y_Knob",
                    "coupled_pinion": {
                        "body": "VarC_XY_Pinion_Y",
                        "origin": [KX, -5.9, 114.5],
                        "axis": [0, 0, 1],
                        "ratio": -1.0,
                    },
                },
                {
                    "name": "VarC_LowerX_Gear",
                    "body": "VarC_XY_LowerX_Gear",
                    "origin": [KX, KY, 67.5],
                    "axis": [0, 0, 1],
                    "clamped_knob": "Lower_X_Knob",
                    "coupled_pinion": {
                        "body": "VarC_XY_Pinion_X",
                        "origin": [75.9, KY, 67.5],
                        "axis": [0, 0, 1],
                        "ratio": -1.0,
                    },
                },
            ],
        },
        "fasteners": [
            {"name": "Vise_M3_Front", "origin_xyz": [66.75, -47.5, 129.25], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Vise_M3_Mid",   "origin_xyz": [66.75, -24.0, 129.25], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Vise_M3_Rear",  "origin_xyz": [66.75,   8.0, 129.25], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "UpperY_Ear_M3", "origin_xyz": [KX - 15.6, KY - 7.5,  121.5], "axis_dir": [0, -1, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "LowerX_Ear_M3", "origin_xyz": [KX - 11.6, KY + 6.5,  74.5],  "axis_dir": [0, 1, 0],  "head_dia": 5.5, "shaft_len": 14.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "ServoY_M25_FL", "origin_xyz": [34.5, -37.9, 110.4], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_Pinion_Y", "VarC_XY_CornerWrap_Clamp"]},
            {"name": "ServoY_M25_FR", "origin_xyz": [56.5, -37.9, 110.4], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_Pinion_Y", "VarC_XY_CornerWrap_Clamp"]},
            {"name": "ServoY_M25_RL", "origin_xyz": [34.5,   2.1, 110.4], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_Pinion_Y", "VarC_XY_CornerWrap_Clamp"]},
            {"name": "ServoY_M25_RR", "origin_xyz": [56.5,   2.1, 110.4], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_Pinion_Y", "VarC_XY_CornerWrap_Clamp"]},
            {"name": "PinionY_M2_F",  "origin_xyz": [45.5, -13.9, 118.0], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_CornerWrap_Clamp"]},
            {"name": "PinionY_M2_R",  "origin_xyz": [45.5,   2.1, 118.0], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_CornerWrap_Clamp"]},
            {"name": "PinionY_M2_L",  "origin_xyz": [37.5,  -5.9, 118.0], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_CornerWrap_Clamp"]},
            {"name": "PinionY_M2_Rt", "origin_xyz": [53.5,  -5.9, 118.0], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_CornerWrap_Clamp"]},
            {"name": "ServoX_M25_FL", "origin_xyz": [64.9,  -7.5,  71.6], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_Pinion_X"]},
            {"name": "ServoX_M25_FR", "origin_xyz": [86.9,  -7.5,  71.6], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_Pinion_X"]},
            {"name": "ServoX_M25_RL", "origin_xyz": [64.9,  32.5,  71.6], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_Pinion_X"]},
            {"name": "ServoX_M25_RR", "origin_xyz": [86.9,  32.5,  71.6], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarC_XY_Pinion_X"]},
            {"name": "PinionX_M2_F",  "origin_xyz": [75.9,  16.5,  64.0], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench"},
            {"name": "PinionX_M2_R",  "origin_xyz": [75.9,  32.5,  64.0], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench"},
            {"name": "PinionX_M2_L",  "origin_xyz": [67.9,  24.5,  64.0], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench"},
            {"name": "PinionX_M2_Rt", "origin_xyz": [83.9,  24.5,  64.0], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench"},
        ],
        "assembly_paths": [
            {
                "name": "Install_UpperY_Gear",
                "bodies": ["VarC_XY_UpperY_Gear"],
                "stage_z_offset_mm": 4.5,
                "waypoints": [[0, 0, -1, 62.8, 10], [1, 0, 0, 35.0, 6]],
                "against": "microscope",
            },
            {
                "name": "Install_LowerX_Gear",
                "bodies": ["VarC_XY_LowerX_Gear"],
                "stage_z_offset_mm": 4.5,
                "waypoints": [[0, 0, -1, 15.4, 4], [1, 0, 0, 35.0, 6]],
                "against": "microscope",
                "already_installed": ["VarC_XY_UpperY_Gear"],
            },
            {
                "name": "Install_Carrier_Subassembly",
                "bodies": [
                    "VarC_XY_Carrier",
                    "VarC_XY_Pinion_Y",
                    "VarC_XY_Pinion_X",
                    "XL430_W250_T",
                    "XL430_W250_T (Ctx_Servo_X)",
                ],
                "stage_z_offset_mm": 4.5,
                "waypoints": [[0, 0, -1, 14.0, 4], [0, -1, 0, 45.0, 8]],
                "against": "microscope",
                "already_installed": ["VarC_XY_UpperY_Gear", "VarC_XY_LowerX_Gear"],
            },
            {
                "name": "Install_CornerWrap_Clamp",
                "bodies": ["VarC_XY_CornerWrap_Clamp"],
                "vector": [1, -1, 0],
                "distance_mm": 40.0,
                "steps": 6,
                "against": "all_other",
            },
        ],
        "ratio_swaps": [
            {"name": "VarC_34T_42T_Torque", "params": {"xy_motor_teeth": "34", "xy_knob_teeth": "42"}},
            {"name": "VarC_40T_36T_Speed",  "params": {"xy_motor_teeth": "40", "xy_knob_teeth": "36"}},
        ],
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_OUT} OK!")


if __name__ == "__main__":
    main()
