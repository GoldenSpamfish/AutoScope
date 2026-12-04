"""Phase 2 (Variant A — Compact Sculpted Side-by-Side): `cad/parts/01_var_a_xy.sc`.

Strict `solidcraft-bottom-up/SKILL.md` workflow:
  1. `component.insert_design` of sibling Tier-0 parts (`00_stage_y_table.sc`, `00_stage_x_carriage.sc`,
     `00_xy_knobs.sc`, and 2x `00_xl430_w250_t.sc`) as `Ref_*` static context.
  2. Model all Variant A XY parts with `Fridge_Bracket.step` smooth sculpted aesthetic:
     - 90 deg Z-rotated Servo X tucked side-by-side next to Servo Y (`X_max = 98.25 mm` incl. shroud -> 15+ mm narrower!).
     - True Over-Stage C-Clamp Hook (`VarA_XY_OverStage_Clamp`) wrapping 7 mm over right stage top with sculpted
       12 mm spring-finger pass-through notch (0 interference across full dX=0..60 mm X-slide stroke!).
     - Monocoque 3-sided Servo X shroud + Front Box Wall with recessed `Fridge_Bracket` triangular/trapezoidal truss pockets
       (`R3.5` corners, `R1.5` floor fillets, `0.7 mm` rim chamfers) + continuous `R2.0` outer / `R3.5-4.0` scoop fillets!
     - Collar-on-Top Upper Y Clamp Gear (`Z=[118,124]` collar, `Z=[110,118]` 32T gear) -> 100% unobstructed 360 deg ear sweep!
     - Ultra-compact Lower X Clamp Gear (`Z=[63.5,71.5]` 32T gear, `Z=[71.5,78.5]` collar, `R_swept = 15.38 mm`, +2.37 mm clear of Servo X!).
     - Full Gate 3 hex-driver access: 4x d6 vertical Spine pass-throughs for Servo Y M2.5 bolts + d19 Pinion Y access port +
       open +X Vise M3 bolts + open -Y front-left Knob Clamp M3 ears + open -Z Servo X / Pinion X bolts!
  3. Final feature: `solid.remove` strips ALL `Ref_*` bodies so `cad/parts/01_var_a_xy.sc` exports ONLY the 6 clean
     Variant A printed bodies with ZERO leaked reference bodies!

Also writes `scans/analysis/var_a_xy_manifest.json` (servo transforms, fastener list, slide-on paths) for `sc_verify_design.py`.

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_var_a_xy
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import scripts.sc_helpers as SC

OUT_SC = SC.PARTS_DIR / "01_var_a_xy.sc"
MANIFEST_OUT = SC.REPO_ROOT / "scans" / "analysis" / "var_a_xy_manifest.json"
SHOT_DIR = SC.REPO_ROOT / "scans" / "analysis" / "sc_var_a_xy_check"

KX, KY = 45.5, 24.5

# Variant A exact servo world matrices (for both Ref context & Assembly manifest)
def servo_y_matrix() -> List[SC.Coord]:
    # HORN UP (+Z), Z_horn = 109.7 -> Z_center = 88.8 (front=105.8, rear=71.8, idler=68.8 -> +9.3 mm above base at dZ=-7!)
    return [1, 0, 0, KX, 0, 1, 0, "24.5 mm - xy_center_dist", 0, 0, 1, 88.8]


def servo_x_matrix() -> List[SC.Coord]:
    # 90-deg side-by-side Ry(180): HORN DOWN (-Z), width 28.5 along X, tail 35.25 along -Y!
    # Z_horn = 71.5 -> Z_center = 92.4 (front=75.4, rear=109.4, idler=112.4)
    return [-1, 0, 0, "45.5 mm + xy_center_dist", 0, 1, 0, KY, 0, 0, -1, 92.4]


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


def build_var_a_xy_commands(
    *,
    standalone: bool = True,
    strip_refs: bool = True,
    as_components: bool = False,
    include_pockets: bool = True,
    include_fillets: bool = True,
) -> List[SC.Cmd]:
    """Build Variant A XY Mod commands.

    - `standalone=True, strip_refs=True`: complete `cad/parts/01_var_a_xy.sc` file with own parameters,
      `insert_design` static references, and final `solid.remove` stripping all `Ref_*` bodies!
    - `standalone=True, strip_refs=False`: keeps `Ref_*` bodies for direct interference checking & visual inspection!
    - `standalone=False, as_components=True`: reusable command block for `@verifier` assembly if needed.
    """
    cmds: List[SC.Cmd] = []
    if standalone:
        cmds.extend([
            SC.cmd("file.new", name="VarA_XY_Mod"),
            SC.add_param("xy_gear_module", "1 mm", comment="Variant A XY spur gear module"),
            SC.add_param("xy_motor_teeth", "32", unit="", comment="Variant A XY motor pinion teeth"),
            SC.add_param("xy_knob_teeth", "32", unit="", comment="Variant A XY knob gear teeth"),
            SC.add_param("xy_center_dist", "(xy_motor_teeth + xy_knob_teeth) * xy_gear_module / 2", comment="32.0 mm default"),
            SC.add_param("gear_face_width", "8 mm", comment="3D-printed spur gear face width"),
            SC.add_param("gear_backlash", "0.18 mm", comment="0.4 mm FDM tooth backlash"),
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

    sy_y = "24.5 mm - xy_center_dist"                      # -7.5 mm at C=32
    sx_x = "45.5 mm + xy_center_dist"                      # +77.5 mm at C=32
    r_m_tip = "(xy_motor_teeth + 2) * xy_gear_module / 2"  # 17.0 mm at 32T
    sy_front_v = "-76.0 mm + xy_center_dist"               # world Y = -51.5 mm ALWAYS

    # Exact outer shroud planes (track xy_center_dist parametrically!)
    x_shroud_in = f"{sx_x} + 15.25 mm"     # 92.75 mm (+1.0 mm clear of Servo X X_max=91.75!)
    x_shroud_out = f"{sx_x} + 20.75 mm"    # 98.25 mm (5.5 mm thick sculpted truss wall; 15.25 mm narrower than v1!)
    Y_SX_F0, Y_SX_F1 = -17.25, -11.75      # Front Servo X wall (5.5 mm thick, +1.0 mm clear of Servo X Y_min=-10.75!)
    Y_SX_R0, Y_SX_R1 = 37.25, 42.75        # Rear Servo X buttress (5.5 mm thick, +1.5 mm clear of Servo X Y_max=35.75!)
    VISE_YS = (-47.5, -24.0, 6.5)          # Clear of ALL vertical driver ports AND R17.6 Spine gear notch -> full 14 mm (5xD) thread!
    VISE_Z = 129.25                        # Dead-centered in 7.5 mm Spine (Z=[125.5, 133.0])!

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
    # PART 1: VarA_XY_Carrier (Compact Sculpted Side-by-Side Monocoque Carrier)
    # ==========================================================================
    BRK = "VarA_XY_Carrier"
    brk_feats: List[str] = []

    def _brk(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                brk_feats.append(nm)

    _begin("VarA_XY_Carrier")

    # 1a. Thick 7.5 mm Under-Stage Spine (Z=[125.5, 133.0]) with linked projection of Stage_Y_Table
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 133.0), name="VarA_Spine_Sk"))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[{"face": [44.0, -21.0, 133.0], "body": "Stage_Y_Table"}],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[30.5, -51.5], p1=[61.0, 10.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="7.5 mm", direction="negative", operation="new",
                body_name=BRK, name="VarA_Spine_Ext"))

    # 1b. Twin Bay 1 & Bay 2 Underside Registration Lugs (Z=[133, 144], 11 mm tall)
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 133.0), name="VarA_BayLugs_Sk"))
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
                targets=[BRK], name="VarA_BayLugs_Ext"))

    # 1c. Sculpted Monocoque Top Bridge Deck (Z=[119.0, 125.5], joins Spine X=[56.5, 65.6] to Servo X Monocoque Block!)
    #     Clears Upper Y Collar & Ear (R_swept=19.58 -> X<=65.08, Y>=4.92) by +0.52 mm across ALL 360 deg!
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 125.5), name="VarA_TopDeck_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[56.5, -51.5], p1=[65.6, 4.4]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="6.5 mm", direction="negative", operation="join",
                targets=[BRK], name="VarA_TopDeck_Ext"))

    # 1d. Servo Y Sculpted Front Wall (Y=[-51.5, -45.5], Z=[105.8, 125.5]) + Servo Y Mount Plate (Z=[105.8, 109.1])
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 125.5), name="VarA_SY_FrontWall_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[30.5, -51.5], p1=[65.6, -45.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="19.7 mm", direction="negative", operation="join",
                targets=[BRK], name="VarA_SY_FrontWall_Ext"))

    # Servo Y Right Gusset Column (X=[60.5, 65.6], Y=[-51.5, -26.5], Z=[105.8, 125.5]) — +2.0 mm ahead of Pinion Y & +0.75 mm clear of Servo Y!
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 125.5), name="VarA_SY_RightCol_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[60.5, -51.5], p1=[65.6, -26.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="19.7 mm", direction="negative", operation="join",
                targets=[BRK], name="VarA_SY_RightCol_Ext"))

    # Servo Y Mount Plate (3.3 mm thick, Z=[105.8, 109.1], +0.6 mm below Pinion Y Z=109.7, X<=62.5 clear of Servo X 63.25!)
    _brk(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 105.8), name="VarA_SY_Plate_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [-18.0, sy_front_v],
        [20.1, sy_front_v],
        [20.1, -19.0],
        [16.5, -19.0],
        [16.5, 11.25],
        [15.0, 12.5],
        [8.0, 12.5],
        [8.0, 11.25],
        [-8.0, 11.25],
        [-8.0, 12.5],
        [-18.0, 12.5],
    ], closed=True))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                targets=[BRK], name="VarA_SY_Plate_Ext"))

    # Fridge_Bracket R4.0 scoop fillets on FrontWall-to-Spine & FrontWall-to-SYPlate BEFORE CenterWeb!
    if include_fillets:
        _brk(SC.fillet_edges(
            [[40.0, -45.5, 125.5], [45.0, -45.5, 109.1]],
            4.0, body=BRK, tangent_chain=False, fit="reduce", name="VarA_FrontWall_ScoopFillets",
        ))

    # Center Longitudinal Spine Web (7 mm thick, X=[42, 49], Z=[109.1, 125.5], clear of Pinion Y!)
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 125.5), name="VarA_SY_CenterWeb_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[42.0, -45.5], p1=[49.0, f"{sy_y} - ({r_m_tip}) - 2.5 mm"]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="16.4 mm", direction="negative", operation="join",
                targets=[BRK], name="VarA_SY_CenterWeb_Ext"))

    # Servo Y Left L-Beam Stiffening Flange (Z=[99.7, 109.1], +1.0 mm clear of Servo Y X=31.25, +2.0 mm clear of Condenser!)
    _brk(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 109.1), name="VarA_SY_LeftRib_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-18.0, sy_front_v], p1=[-15.25, 12.5]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="9.4 mm", direction="negative", operation="join",
                targets=[BRK], name="VarA_SY_LeftRib_Ext"))

    # Servo Y Horn Slot (d21.4 +-1.0) + 4x M2.5 +-1.0 Radial Backlash Slots
    _brk(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 109.1), name="VarA_SY_Slots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[0.0, -1.0], p1=[0.0, 1.0], width="21.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-11.0, 7.0], p1=[-11.0, 9.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[11.0, 7.0], p1=[11.0, 9.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-11.0, -33.0], p1=[-11.0, -31.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[11.0, -33.0], p1=[11.0, -31.0], width="2.8 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="5 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarA_SY_Slots_Cut"))

    # GATE 3 HEX-DRIVER ACCESS: 4x d6.4 vertical pass-through holes + d21.6 Pinion Y M2 access port straight through Spine & Lugs!
    _brk(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 145.0), name="VarA_SY_DriverPorts_Sk"))
    for dx, dy in ((-11.0, 8.0), (11.0, 8.0), (-11.0, -32.0), (11.0, -32.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[dx, dy], diameter="6.4 mm"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="21.6 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="27 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarA_SY_DriverPorts_Cut"))

    # 1e. Sculpted Monocoque Servo X Cradle — ONE seamless outer block + ONE cavity cut (ZERO coplanar wall seams -> 100% invariant on ANY ratio swap!)
    #     Outer block: X=[65.6, sx_x+20.75], Y=[Y_SX_F0, Y_SX_R1], Z=[72.1, 125.5]
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 72.1), name="VarA_SX_Block_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[65.6, Y_SX_F0], p1=[x_shroud_out, Y_SX_R1]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="53.4 mm", direction="positive", operation="join",
                targets=[BRK], name="VarA_SX_Block_Ext"))

    #     Inner Servo X Plate lip extending from X=65.6 inward to sx_x - 14.0 (= 63.5 at C=32, 62.5 at C=31)
    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 72.1), name="VarA_SX_PlateLip_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-14.0, Y_SX_F0 - KY], p1=[0.0, Y_SX_R1 - KY]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                targets=[BRK], name="VarA_SX_PlateLip_Ext"))

    #     Carve open the interior Servo X cavity (X=[64.0, x_shroud_in], Y=[Y_SX_F1, Y_SX_R0], Z=[75.4, 119.0])!
    _brk(SC.cmd("sketch.create", plane=_xy(0, 0, 75.4), name="VarA_SX_Cavity_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[64.0, Y_SX_F1], p1=[x_shroud_in, Y_SX_R0]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="43.6 mm", direction="positive", operation="cut",
                targets=[BRK], name="VarA_SX_Cavity_Cut"))

    #     Cut open JST cable plug window straight through Top Deck over Servo X JST ports (Y=[5.4, 15.4], X=[65.15, 89.85])!
    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 125.5), name="VarA_JST_Window_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.rounded", p0=[-8.5, -21.0], p1=[11.0, -7.0], radius="3.0 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="7.5 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarA_JST_Window_Cut"))

    #     - Forward Tail Downward Stiffener Flange (Z=[66.6, 72.1], 5.5 mm deep, inset 3.25 mm from outer wall so R2.0 edge stays unbroken!)
    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 72.1), name="VarA_SX_TailRib_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-14.0, Y_SX_F0 - KY], p1=[17.5, f"-({r_m_tip}) - 2.5 mm"]))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="5.5 mm", direction="negative", operation="join",
                targets=[BRK], name="VarA_SX_TailRib_Ext"))

    #     - Servo X Horn Slot (d21.4 +-1.0 along X!) + 4x M2.5 +-1.0 Radial Backlash Slots (along X!) + Tail Counterbores
    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 75.4), name="VarA_SX_Slots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-1.0, 0.0], p1=[1.0, 0.0], width="21.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-12.0, 8.0], p1=[-10.0, 8.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[10.0, 8.0], p1=[12.0, 8.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-12.0, -32.0], p1=[-10.0, -32.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[10.0, -32.0], p1=[12.0, -32.0], width="2.8 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="10 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarA_SX_Slots_Cut"))

    _brk(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 66.6), name="VarA_SX_TailCB_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-12.0, -32.0], p1=[-10.0, -32.0], width="6.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[10.0, -32.0], p1=[12.0, -32.0], width="6.4 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="5.5 mm", direction="positive", operation="cut",
                targets=[BRK], name="VarA_SX_TailCB_Cut"))

    # 1f. Gate 4 Semicircular UpperY_Gear Drop-In Relief Notch in Spine (R=17.6 mm around (45.5, 24.5))
    #     Allows Carrier sub-assembly to lift straight UP +Z 14 mm into Stage Bays past installed UpperY_Gear!
    _brk(SC.cmd("sketch.create", plane=_xy(KX, KY, 133.0), name="VarA_Spine_GearNotch_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="35.2 mm"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="7.5 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarA_Spine_GearNotch_Cut"))

    # 1f2. 3x Direct-Tap m3_tap_dia (14 mm deep = 5xD!) Horizontal C-Clamp Holes in Spine
    _brk(SC.cmd("sketch.create", plane=_yz(61.0, 0, 0), name="VarA_Spine_M3Tap_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="m3_tap_dia"))
    _fin(cmds)
    _brk(SC.cmd("solid.extrude", distance="14 mm", direction="negative", operation="cut",
                targets=[BRK], name="VarA_Spine_M3Tap_Cut"))

    # 1g. `Fridge_Bracket.step` Recessed Triangular & Trapezoidal Truss Pockets (rounded corners + floor fillet + rim chamfer!)
    if include_pockets:
        # Twin recessed triangular truss pockets on Outer Right Shroud Wall (X = x_shroud_out, depth = 2.5 mm -> 3.0 mm solid web!)
        # Note: plane origin uses literal numeric 98.25 for default C=32? NO — use expression x_shroud_out and cut via sketch + floor/rim fillet!
        # Since truss_pocket_cmds computes world floor_pt/rim_pt via float(origin), we apply pockets cleanly on parametric plane:
        p_outer = _yz(x_shroud_out, 0, 0)
        # Pocket A (lower-front triangle) & Pocket B (upper-rear triangle) separated by a 5.5 mm diagonal truss rib!
        tri_a = [[-11.0, 79.0], [33.0, 79.0], [-11.0, 114.5]]
        tri_b = [[36.5, 85.0], [36.5, 119.0], [-4.0, 119.0]]
        for pname, tpts in (("VarA_OuterPocketA", tri_a), ("VarA_OuterPocketB", tri_b)):
            _brk(SC.cmd("sketch.create", plane=p_outer, name=f"{pname}_Sk"))
            cmds.extend(SC.rounded_polygon_cmds(tpts, radii=3.5, constrain=True))
            cmds.append(SC.cmd("sketch.finish"))
            _brk(SC.cmd("solid.extrude", distance="2.5 mm", direction="negative", operation="cut",
                        targets=[BRK], name=f"{pname}_Cut"))
        # Floor fillets & rim chamfers on outer pockets (picked at C=32 default; persistent topology follows x_shroud_out on 28:34!)
        if include_fillets:
            _brk(SC.fillet_edges(
                [[95.75, 11.0, 79.0], [95.75, 16.0, 119.0]],
                1.5, body=BRK, tangent_chain=True, fit="reduce", name="VarA_OuterPocket_FloorFillets",
            ))
            _brk(SC.chamfer_edges(
                [[98.25, 11.0, 79.0], [98.25, 16.0, 119.0]],
                0.7, body=BRK, tangent_chain=True, name="VarA_OuterPocket_RimChamfers",
            ))

        # Recessed truss pocket on Rear Buttress Wall (Y = Y_SX_R1 = 42.75, +Y facing rear, tracks sx_x!)
        p_rear = _xz(sx_x, Y_SX_R1, 0)
        rear_tri = [[-6.0, 80.5], [14.0, 80.5], [14.0, 114.0], [-6.0, 114.0]]
        _brk(SC.cmd("sketch.create", plane=p_rear, name="VarA_RearPocket_Sk"))
        cmds.extend(SC.rounded_polygon_cmds(rear_tri, radii=3.5, constrain=True))
        cmds.append(SC.cmd("sketch.finish"))
        _brk(SC.cmd("solid.extrude", distance="2.5 mm", direction="positive", operation="cut",
                    targets=[BRK], name="VarA_RearPocket_Cut"))
        if include_fillets:
            _brk(SC.fillet_edges([[81.5, Y_SX_R1 - 2.5, 80.5]], 1.5, body=BRK, tangent_chain=True, fit="reduce", name="VarA_RearPocket_FloorFillet"))
            _brk(SC.chamfer_edges([[81.5, Y_SX_R1, 80.5]], 0.7, body=BRK, tangent_chain=True, name="VarA_RearPocket_RimChamfer"))

        # Recessed trapezoidal truss pocket on Front Servo Y Wall (Y = -51.5, -Y facing front!)
        p_front = _xz(0, -51.5, 0)
        front_trap = [[35.5, 111.5], [60.0, 111.5], [60.0, 121.5], [35.5, 121.5]]
        _brk(SC.cmd("sketch.create", plane=p_front, name="VarA_FrontPocket_Sk"))
        cmds.extend(SC.rounded_polygon_cmds(front_trap, radii=2.5, constrain=True))
        cmds.append(SC.cmd("sketch.finish"))
        _brk(SC.cmd("solid.extrude", distance="2.2 mm", direction="negative", operation="cut",
                    targets=[BRK], name="VarA_FrontPocket_Cut"))
        if include_fillets:
            _brk(SC.fillet_edges([[47.5, -49.3, 111.5]], 1.2, body=BRK, tangent_chain=True, fit="reduce", name="VarA_FrontPocket_FloorFillet"))
            _brk(SC.chamfer_edges([[47.5, -51.5, 111.5]], 0.6, body=BRK, tangent_chain=True, name="VarA_FrontPocket_RimChamfer"))

    # 1h. Continuous Internal Scoop Fillets (R3.5) + External Ergonomic Fillets (R2.0) + Bay Lug Lead-In Chamfers (1.0 mm)
    if include_fillets:
        # Internal structural roots inside Servo X monocoque cage (+9.6 mm above Servo X at TopDeck!)
        _brk(SC.fillet_edges(
            [
                [92.75, 12.0, 119.0],          # OuterWall to TopDeck internal root
                [79.0, Y_SX_R0, 119.0],        # RearWall to TopDeck internal root
                [79.0, Y_SX_F1, 119.0],        # FrontWall to TopDeck internal root
            ],
            3.5, body=BRK, tangent_chain=False, fit="reduce", name="VarA_TopDeck_InternalFillets",
        ))
        _brk(SC.fillet_edges(
            [
                [92.75, 12.0, 75.4],           # OuterWall to SX Plate (+1.0 mm clear of Servo X -> R0.9 fits cleanly!)
                [79.0, Y_SX_R0, 75.4],         # RearWall to SX Plate (+1.5 mm clear!)
                [79.0, Y_SX_F1, 75.4],         # FrontWall to SX Plate (+1.0 mm clear!)
            ],
            0.9, body=BRK, tangent_chain=False, fit="reduce", name="VarA_SX_PlateRootFillets",
        ))
        # External ergonomic outer perimeter edges (R2.0 mm — ZERO sharp exposed corners!)
        _brk(SC.fillet_edges(
            [
                [30.5, -51.5, 129.25],
                [30.5, 10.5, 129.25],
                [61.0, -51.5, 129.25],
                [61.0, 10.5, 129.25],
                [98.25, Y_SX_F0, 98.0],        # Shroud front-right outer vertical
                [98.25, Y_SX_R1, 98.0],        # Shroud rear-right outer vertical
                [98.25, 12.0, 125.5],          # Shroud top-right outer horizontal
                [79.0, Y_SX_R1, 125.5],        # Rear buttress top outer horizontal
                [79.0, Y_SX_F0, 125.5],        # Front buttress top outer horizontal
                [65.6, Y_SX_R1, 98.0],         # Rear buttress inner vertical
                [98.25, 12.0, 72.1],           # Shroud bottom-right outer horizontal
                [79.0, Y_SX_R1, 72.1],         # Rear buttress bottom horizontal
                [27.5, -51.5, 104.5],          # Left rib front vertical
                [27.5, 5.0, 104.5],            # Left rib rear vertical
            ],
            2.0, body=BRK, tangent_chain=False, fit="reduce", name="VarA_Carrier_ExternalFillets",
        ))
        _brk(SC.chamfer_edges(
            [
                [44.0, -46.95, 144.0],
                [44.0, -23.95, 144.0],
                [44.0, -18.45, 144.0],
                [44.0, 7.55, 144.0],
            ],
            1.0, body=BRK, tangent_chain=False, name="VarA_BayLug_LeadChamfers",
        ))

    _style("VarA_XY_Carrier", BRK, SC.COLOR_SLATE_BLUE)
    cmds.append(SC.group_timeline("VarA XY Carrier Bracket", features=brk_feats))

    # ==========================================================================
    # PART 2: VarA_XY_OverStage_Clamp (True C-Clamp Over-Stage Top Hook + 12 mm Spring-Finger Notch!)
    # ==========================================================================
    CLAMP = "VarA_XY_OverStage_Clamp"
    cl_feats: List[str] = []

    def _cl(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                cl_feats.append(nm)

    _begin("VarA_XY_OverStage_Clamp")

    # 2a. Rigid 6.5 mm vertical clamping jaw stopping at Z=149.5 (-0.5 mm BELOW Stage X spring finger Z=150.0!)
    _cl(SC.cmd("sketch.create", plane=_xy(0, 0, 125.75), name="VarA_Clamp_Jaw_Sk"))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[{"face": [61.0, -20.0, 140.0], "body": "Stage_Y_Table"}],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd(
        "sketch.rectangle.two_point",
        p0=["61 mm + print_clearance", -51.5],
        p1=["67.5 mm + print_clearance", 10.5],
    ))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="23.75 mm", direction="positive", operation="new",
               body_name=CLAMP, name="VarA_Clamp_Jaw_Ext"))

    # 2a2. Dual Hook Riser Pillars (Z=[149.5, 150.25], leaving Y=[-38.5, -26.5] recessed to Z=149.5 for spring finger!)
    _cl(SC.cmd("sketch.create", plane=_xy(0, 0, 149.5), name="VarA_Clamp_HookRisers_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["61 mm + print_clearance", -51.5], p1=["67.5 mm + print_clearance", -38.5]))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["61 mm + print_clearance", -26.5], p1=["67.5 mm + print_clearance", 10.5]))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="0.75 mm", direction="positive", operation="join",
               targets=[CLAMP], name="VarA_Clamp_HookRisers_Ext"))

    # 2b. Dual Sculpted Over-Stage Top Hooks (X=[54.0, 67.75], Z=[150.25, 153.25], 7 mm over stage top!)
    #     Leaves Y=[-38.5, -26.5] (12 mm notch) recessed to Z=149.5 -> +0.50 mm BELOW spring finger across dX=0..60 mm!
    _cl(SC.cmd("sketch.create", plane=_xy(0, 0, 150.25), name="VarA_Clamp_TopHooks_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[54.0, -51.5], p1=["67.5 mm + print_clearance", -38.5]))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[54.0, -26.5], p1=["67.5 mm + print_clearance", 10.5]))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="3.0 mm", direction="positive", operation="join",
               targets=[CLAMP], name="VarA_Clamp_TopHooks_Ext"))

    # 2c. 3x Counterbored m3_hole_dia horizontal bolts (100% unobstructed +X hex-driver access!)
    _cl(SC.cmd("sketch.create", plane=_yz("67.5 mm + print_clearance", 0, 0), name="VarA_Clamp_M3_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="m3_hole_dia"))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="8 mm", direction="negative", operation="cut",
               targets=[CLAMP], name="VarA_Clamp_M3_Cut"))

    _cl(SC.cmd("sketch.create", plane=_yz("67.5 mm + print_clearance", 0, 0), name="VarA_Clamp_CB_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="5.8 mm"))
    _fin(cmds)
    _cl(SC.cmd("solid.extrude", distance="3.2 mm", direction="negative", operation="cut",
               targets=[CLAMP], name="VarA_Clamp_CB_Cut"))

    # 2d. Fridge_Bracket recessed weight-relief pocket on upper clamp face + smooth ergonomic fillets & hook bevels!
    if include_pockets:
        p_cl = _yz("67.5 mm + print_clearance", 0, 0)
        _cl(SC.cmd("sketch.create", plane=p_cl, name="VarA_Clamp_ReliefPocket_Sk"))
        cmds.extend(SC.rounded_polygon_cmds([[-47.5, 136.5], [4.5, 136.5], [4.5, 146.5], [-47.5, 146.5]], radii=3.0, constrain=True))
        cmds.append(SC.cmd("sketch.finish"))
        _cl(SC.cmd("solid.extrude", distance="2.0 mm", direction="negative", operation="cut",
                   targets=[CLAMP], name="VarA_Clamp_ReliefPocket_Cut"))
        if include_fillets:
            _cl(SC.fillet_edges([[65.75, -20.0, 136.5]], 1.0, body=CLAMP, tangent_chain=True, fit="reduce", name="VarA_Clamp_PocketFloorFillet"))
            _cl(SC.chamfer_edges([[67.75, -20.0, 136.5]], 0.6, body=CLAMP, tangent_chain=True, name="VarA_Clamp_PocketRimChamfer"))

    if include_fillets:
        _cl(SC.fillet_edges(
            [[67.75, -51.5, 138.0], [67.75, 10.5, 138.0]],
            2.0, body=CLAMP, tangent_chain=False, fit="reduce", name="VarA_Clamp_VertFillets",
        ))
        _cl(SC.fillet_edges(
            [[67.75, -45.0, 153.25], [67.75, -9.0, 153.25]],
            1.2, body=CLAMP, tangent_chain=False, fit="reduce", name="VarA_Clamp_TopOuterFillets",
        ))
        _cl(SC.chamfer_edges(
            [
                [54.0, -45.0, 153.25],
                [54.0, -9.0, 153.25],
                [60.0, -38.5, 153.25],
                [60.0, -26.5, 153.25],
            ],
            0.8, body=CLAMP, tangent_chain=False, name="VarA_Clamp_HookBevels",
        ))

    _style("VarA_XY_OverStage_Clamp", CLAMP, SC.COLOR_SLATE_BLUE)
    cmds.append(SC.group_timeline("VarA Over-Stage C-Clamp", features=cl_feats))

    # ==========================================================================
    # PART 3: VarA_XY_UpperY_Gear (Collar-ON-TOP Z=[117.7,123.7], 32T Gear Z=[109.7,117.7], total height=14.0 mm!)
    #         -> 100% Unobstructed 360 deg Ear Rotation + Open -Y Gate 3 Access + Clear Gate 4 Drop!
    # ==========================================================================
    UGEAR = "VarA_XY_UpperY_Gear"
    ug_feats: List[str] = []

    def _ug(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                ug_feats.append(nm)

    _begin("VarA_XY_UpperY_Gear")

    gcmds, gf = _named_gear(
        "VarA_UpperY_Gear",
        module_expr="xy_gear_module",
        teeth_expr="xy_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, KY, 109.7],
        axis="+Z",
        rotation_deg_expr="90",
        operation="new",
        body_name=UGEAR,
    )
    cmds.extend(gcmds)
    ug_feats.extend(gf)

    # Top Split Pinch Collar (Z=[117.7, 123.7], OD=28.6 mm, height 6.0 mm -> total 14.0 mm < 14.29 mm Frame gap!)
    # Pinch ear offset X_local=-15.6, Y_local=-7.5 -> Gate 3 d6.7 hex-driver clears Collar, Knob, Pinion Y, Spine, AND Condenser!
    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 117.7), name="VarA_UpperY_Collar_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="28.6 mm"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="6.0 mm", direction="positive", operation="join",
               targets=[UGEAR], name="VarA_UpperY_Collar_Ext"))

    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 117.7), name="VarA_UpperY_Ear_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.rounded", p0=[-18.2, -7.5], p1=[-10.5, 9.0], radius="2.2 mm"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="6.0 mm", direction="positive", operation="join",
               targets=[UGEAR], name="VarA_UpperY_Ear_Ext"))

    # Two-stage exact knob bore (+0.125 mm radial clearance everywhere matching 00_xy_knobs.sc!)
    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 123.7), name="VarA_UpperY_BoreTop_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.5 mm + print_clearance"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="2.2 mm", direction="negative", operation="cut",
               targets=[UGEAR], name="VarA_UpperY_BoreTop_Cut"))

    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 121.5), name="VarA_UpperY_BoreTaper_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.5 mm + print_clearance"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="11.8 mm", direction="negative", taper="-3.5 deg",
               operation="cut", targets=[UGEAR], name="VarA_UpperY_BoreTaper_Cut"))

    # 1.5 mm Split Pinch Slot (Z=[118.1, 123.7] -> leaves all 32 gear teeth unbroken 360 deg!)
    _ug(SC.cmd("sketch.create", plane=_xy(KX, KY, 123.7), name="VarA_UpperY_Slot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-19.0, -0.75], p1=[-10.0, 0.75]))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="5.6 mm", direction="negative", operation="cut",
               targets=[UGEAR], name="VarA_UpperY_Slot_Cut"))

    # Tangential M3 Pinch Bolt at X_local=-15.6, Z=121.3 (+0.25 mm above Pinion Y 117.7, +0.85 mm below Spine 125.5!)
    _ug(SC.cmd("sketch.create", plane=_xz(KX, KY - 7.5, 0), name="VarA_UpperY_M3Clr_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-15.6, 121.3], diameter="m3_hole_dia"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="7.2 mm", direction="negative", operation="cut",
               targets=[UGEAR], name="VarA_UpperY_M3Clr_Cut"))

    _ug(SC.cmd("sketch.create", plane=_xz(KX, KY + 0.75, 0), name="VarA_UpperY_M3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-15.6, 121.3], diameter="m3_tap_dia"))
    _fin(cmds)
    _ug(SC.cmd("solid.extrude", distance="8.3 mm", direction="negative", operation="cut",
               targets=[UGEAR], name="VarA_UpperY_M3Tap_Cut"))

    if include_fillets:
        _ug(SC.chamfer_edges(
            [[KX + 14.3, KY, 123.7], [KX + 12.375, KY, 123.7]],
            0.7, body=UGEAR, tangent_chain=False, name="VarA_UpperY_RimChamfers",
        ))

    _style("VarA_XY_UpperY_Gear", UGEAR, SC.COLOR_AMBER_ORANGE)
    cmds.append(SC.group_timeline("VarA Upper Y Clamp Gear", features=ug_feats))

    # ==========================================================================
    # PART 4: VarA_XY_LowerX_Gear (32T Gear Z=[63.5, 71.5] + Compact Collar Z=[71.5, 77.3], total height=13.8 mm!)
    #         Ear on -X side facing +Y REAR (X_local=-11.6, Y_local=+6.5, Z=75.0) -> 100% open Gate 3 + +2.10 mm 360-deg Servo X gap!
    # ==========================================================================
    LGEAR = "VarA_XY_LowerX_Gear"
    lg_feats: List[str] = []

    def _lg(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                lg_feats.append(nm)

    _begin("VarA_XY_LowerX_Gear")

    gcmds, gf = _named_gear(
        "VarA_LowerX_Gear",
        module_expr="xy_gear_module",
        teeth_expr="xy_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, KY, 63.5],
        axis="+Z",
        rotation_deg_expr="0",
        operation="new",
        body_name=LGEAR,
    )
    cmds.extend(gcmds)
    lg_feats.extend(gf)

    # Compact Split Collar above gear (Z=[71.5, 77.3], OD=21.0 mm, ear x in [-14.0, -7.5], y in [-8.5, +6.5] -> R_swept=15.65 mm!)
    _lg(SC.cmd("sketch.create", plane=_xy(KX, KY, 71.5), name="VarA_LowerX_Collar_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="21.0 mm"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="5.8 mm", direction="positive", operation="join",
               targets=[LGEAR], name="VarA_LowerX_Collar_Ext"))

    _lg(SC.cmd("sketch.create", plane=_xy(KX, KY, 71.5), name="VarA_LowerX_Ear_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.rounded", p0=[-14.0, -8.5], p1=[-7.5, 6.5], radius="2.0 mm"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="5.8 mm", direction="positive", operation="join",
               targets=[LGEAR], name="VarA_LowerX_Ear_Ext"))

    # Exact 2.9 deg tapered bore matching Lower_X_Knob (Z=[63.5, 77.3], +0.156 mm radial clearance everywhere!)
    _lg(SC.cmd("sketch.create", plane=_xy(KX, KY, 77.3), name="VarA_LowerX_BoreTaper_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="15.53 mm + print_clearance"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="13.8 mm", direction="negative", taper="-2.9 deg",
               operation="cut", targets=[LGEAR], name="VarA_LowerX_BoreTaper_Cut"))

    _lg(SC.cmd("sketch.create", plane=_xy(KX, KY, 77.3), name="VarA_LowerX_Slot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-15.0, -0.75], p1=[-6.0, 0.75]))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="5.4 mm", direction="negative", operation="cut",
               targets=[LGEAR], name="VarA_LowerX_Slot_Cut"))

    # Tangential M3 Pinch Bolt entering from +Y (REAR) at X=KX-11.6=33.9, Y=KY+6.5=31.0, Z=75.0 (direction="positive" -> -Y!)
    _lg(SC.cmd("sketch.create", plane=_xz(KX, KY + 6.5, 0), name="VarA_LowerX_M3Clr_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-11.6, 75.0], diameter="m3_hole_dia"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="6.0 mm", direction="positive", operation="cut",
               targets=[LGEAR], name="VarA_LowerX_M3Clr_Cut"))

    _lg(SC.cmd("sketch.create", plane=_xz(KX, KY - 0.75, 0), name="VarA_LowerX_M3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-11.6, 75.0], diameter="m3_tap_dia"))
    _fin(cmds)
    _lg(SC.cmd("solid.extrude", distance="7.8 mm", direction="positive", operation="cut",
               targets=[LGEAR], name="VarA_LowerX_M3Tap_Cut"))

    if include_fillets:
        _lg(SC.chamfer_edges(
            [[KX + 10.5, KY, 77.3], [KX + 7.89, KY, 77.3]],
            0.7, body=LGEAR, tangent_chain=False, name="VarA_LowerX_RimChamfers",
        ))

    _style("VarA_XY_LowerX_Gear", LGEAR, SC.COLOR_AMBER_ORANGE)
    cmds.append(SC.group_timeline("VarA Lower X Clamp Gear", features=lg_feats))

    # ==========================================================================
    # PART 5: VarA_XY_Pinion_Y & VarA_XY_Pinion_X (Flat 8 mm 32T Direct XL430 Horn Mount)
    # ==========================================================================
    PIN_Y, PIN_X = "VarA_XY_Pinion_Y", "VarA_XY_Pinion_X"
    pin_feats: List[str] = []

    def _pin(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                pin_feats.append(nm)

    _begin("VarA_XY_Pinion_Y")
    gcmds, gf = _named_gear(
        "VarA_PinionY",
        module_expr="xy_gear_module",
        teeth_expr="xy_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, sy_y, 109.7],
        axis="+Z",
        rotation_deg_expr="90 + 180 / xy_motor_teeth",
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=PIN_Y,
    )
    cmds.extend(gcmds)
    pin_feats.extend(gf)

    _pin(SC.cmd("sketch.create", plane=_xy(KX, sy_y, 109.7), name="VarA_PinionY_M2_Sk"))
    for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="2.3 mm"))
    _fin(cmds)
    _pin(SC.cmd("solid.extrude", distance="gear_face_width", direction="positive", operation="cut",
                targets=[PIN_Y], name="VarA_PinionY_M2_Cut"))

    _pin(SC.cmd("sketch.create", plane=_xy(KX, sy_y, "109.7 mm + gear_face_width"), name="VarA_PinionY_CB_Sk"))
    for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="4.4 mm"))
    _fin(cmds)
    _pin(SC.cmd("solid.extrude", distance="2.2 mm", direction="negative", operation="cut",
                targets=[PIN_Y], name="VarA_PinionY_CB_Cut"))

    if include_fillets:
        _pin(SC.fillet_edges(
            [[KX + 4.25, KY - 32.0, 117.7], [KX + 4.25, KY - 32.0, 109.7]],
            0.5, body=PIN_Y, tangent_chain=False, fit="reduce", name="VarA_PinionY_BoreFillets",
        ))
    _style("VarA_XY_Pinion_Y", PIN_Y, SC.COLOR_TEAL_CYAN)

    _begin("VarA_XY_Pinion_X")
    gcmds, gf = _named_gear(
        "VarA_PinionX",
        module_expr="xy_gear_module",
        teeth_expr="xy_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[sx_x, KY, 71.5],
        axis="-Z",
        rotation_deg_expr="180 + 180 / xy_motor_teeth",
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=PIN_X,
    )
    cmds.extend(gcmds)
    pin_feats.extend(gf)

    _pin(SC.cmd("sketch.create", plane=_xy(sx_x, KY, 71.5), name="VarA_PinionX_M2_Sk"))
    for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="2.3 mm"))
    _fin(cmds)
    _pin(SC.cmd("solid.extrude", distance="gear_face_width", direction="negative", operation="cut",
                targets=[PIN_X], name="VarA_PinionX_M2_Cut"))

    _pin(SC.cmd("sketch.create", plane=_xy(sx_x, KY, "71.5 mm - gear_face_width"), name="VarA_PinionX_CB_Sk"))
    for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="4.4 mm"))
    _fin(cmds)
    _pin(SC.cmd("solid.extrude", distance="2.2 mm", direction="positive", operation="cut",
                targets=[PIN_X], name="VarA_PinionX_CB_Cut"))

    if include_fillets:
        _pin(SC.fillet_edges(
            [[KX + 32.0 + 4.25, KY, 63.5], [KX + 32.0 + 4.25, KY, 71.5]],
            0.5, body=PIN_X, tangent_chain=False, fit="reduce", name="VarA_PinionX_BoreFillets",
        ))
    _style("VarA_XY_Pinion_X", PIN_X, SC.COLOR_TEAL_CYAN)
    cmds.append(SC.group_timeline("VarA XY Motor Pinions", features=pin_feats))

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
    print("=== Building Variant A (`cad/parts/01_var_a_xy.sc`) — Strict Bottom-Up ===")
    # 1. First build with refs kept into a temporary file so we can run full 32:32 & 28:34 interference + snapshots!
    tmp_ctx = SC.PARTS_DIR / "_tmp_var_a_ctx.sc"
    res_ctx = SC.run_script(
        build_var_a_xy_commands(standalone=True, strip_refs=False),
        save_file=tmp_ctx,
        param_check="strict",
    )
    ctx_bodies = res_ctx.get("bodies", [])
    print(f"Context build OK! Total bodies (with refs): {len(ctx_bodies)}")
    for b in ctx_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:32s} closed={b['closed']} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    # Identify exact Ref_* body names so solid.remove strips 100% of them!
    ref_body_names = [b["name"] for b in ctx_bodies if not b["name"].startswith("VarA_")]
    print("Ref bodies to strip:", ref_body_names)

    # Check exact B-Rep interference (32:32 default AND 28:34 stress swap!)
    int32 = SC.run_script([SC.cmd("inspect.interference", budget_s=60)], in_file=tmp_ctx, param_check="strict", results=True)
    hits32 = [p for p in (int32[-1] if isinstance(int32, list) else int32.get("results", [{}])[-1]).get("overlaps", []) if float(p.get("volume_mm3", 0)) >= 0.05]
    print(f"[32:32] Context Overlaps: {len(hits32)} {[(p['a'], p['b'], round(p.get('volume_mm3',0),3)) for p in hits32]}")

    int28 = SC.run_script(
        [SC.cmd("inspect.interference", budget_s=60)],
        in_file=tmp_ctx,
        params={"xy_motor_teeth": "28", "xy_knob_teeth": "34"},
        param_check="strict",
        results=True,
    )
    hits28 = [p for p in (int28[-1] if isinstance(int28, list) else int28.get("results", [{}])[-1]).get("overlaps", []) if float(p.get("volume_mm3", 0)) >= 0.05]
    print(f"[28:34] Context Overlaps: {len(hits28)} {[(p['a'], p['b'], round(p.get('volume_mm3',0),3)) for p in hits28]}")

    # Check Stage_X_Carriage at dX=+60 mm (Gate 2 Over-Stage Hook clearance!)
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
    print(f"[dX=+60] Over-Stage Hook Overlaps: {len(hits_dx60)} {[(p['a'], p['b'], round(p.get('volume_mm3',0),3)) for p in hits_dx60]}")

    # Capture crisp snapshots with context + isolated bracket (to compare against Fridge_Bracket.step!)
    _snap(tmp_ctx, SHOT_DIR / "var_a_right_iso.png", {"target": [65.0, 0.0, 112.0], "yaw": -0.85, "pitch": 0.30, "distance": 210.0})
    _snap(tmp_ctx, SHOT_DIR / "var_a_rear_iso.png", {"target": [68.0, 12.0, 112.0], "yaw": -2.25, "pitch": 0.25, "distance": 205.0})
    _snap(tmp_ctx, SHOT_DIR / "var_a_under_gears.png", {"target": [62.0, 5.0, 96.0], "yaw": -1.10, "pitch": -0.55, "distance": 195.0})

    # 2. Now build the FINAL clean `cad/parts/01_var_a_xy.sc` with exact Ref_* removal!
    final_cmds = build_var_a_xy_commands(standalone=True, strip_refs=False)
    final_cmds.append(SC.remove_bodies(ref_body_names))
    res_fin = SC.run_script(final_cmds, save_file=OUT_SC, param_check="strict")
    fin_bodies = res_fin.get("bodies", [])
    print(f"\nSaved CLEAN `{OUT_SC}` OK! Surviving bodies: {len(fin_bodies)} (ZERO leaked Ref_* bodies!)")
    for b in fin_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:28s} closed={b['closed']} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    _snap(OUT_SC, SHOT_DIR / "var_a_parts_only.png", {"target": [64.0, -4.0, 112.0], "yaw": -0.75, "pitch": 0.35, "distance": 185.0})
    tmp_ctx.unlink(missing_ok=True)

    # Assert strict perfection!
    assert len(fin_bodies) == 6 and all(b["name"].startswith("VarA_") and b["closed"] for b in fin_bodies)
    assert len(hits32) == 0, f"32:32 interferences: {hits32}"
    assert len(hits28) == 0, f"28:34 interferences: {hits28}"
    assert len(hits_dx60) == 0, f"dX=60 interferences: {hits_dx60}"

    # Write Gate 1-5 verification manifest matching `scripts/sc_verify_design.py` schema!
    manifest = {
        "name": "Variant A — Compact Sculpted Side-by-Side XY",
        "part_file": "cad/parts/01_var_a_xy.sc",
        "context_inserts": [
            {
                "path": "cad/parts/00_xl430_w250_t.sc",
                "name": "Ctx_Servo_Y",
                "matrix": [1, 0, 0, 45.5, 0, 1, 0, -7.5, 0, 0, 1, 88.8],
            },
            {
                "path": "cad/parts/00_xl430_w250_t.sc",
                "name": "Ctx_Servo_X",
                "matrix": [-1, 0, 0, 77.5, 0, 1, 0, 24.5, 0, 0, -1, 92.4],
            },
        ],
        "mod_bodies": [
            "VarA_XY_Carrier",
            "VarA_XY_OverStage_Clamp",
            "VarA_XY_UpperY_Gear",
            "VarA_XY_LowerX_Gear",
            "VarA_XY_Pinion_Y",
            "VarA_XY_Pinion_X",
            "XL430_W250_T",
        ],
        "printed_bodies": [
            "VarA_XY_Carrier",
            "VarA_XY_OverStage_Clamp",
            "VarA_XY_UpperY_Gear",
            "VarA_XY_LowerX_Gear",
            "VarA_XY_Pinion_Y",
            "VarA_XY_Pinion_X",
        ],
        "ignore_pairs": [],
        "slew": {
            "stage_x_bodies": ["Stage_X_Carriage"],
            "stage_x_travels": [0.0, 60.0],
            "stage_yz_bodies": [
                "VarA_XY_Carrier",
                "VarA_XY_OverStage_Clamp",
                "VarA_XY_UpperY_Gear",
                "VarA_XY_LowerX_Gear",
                "VarA_XY_Pinion_Y",
                "VarA_XY_Pinion_X",
                "XL430_W250_T",
            ],
            "stage_yz_corners": [[-15.0, -7.0], [-15.0, 4.5], [15.0, -7.0], [15.0, 4.5]],
            "rotating_gears": [
                {
                    "name": "VarA_UpperY_Gear",
                    "body": "VarA_XY_UpperY_Gear",
                    "origin": [KX, KY, 113.7],
                    "axis": [0, 0, 1],
                    "clamped_knob": "Upper_Y_Knob",
                    "coupled_pinion": {
                        "body": "VarA_XY_Pinion_Y",
                        "origin": [KX, -7.5, 113.7],
                        "axis": [0, 0, 1],
                        "ratio": -1.0,
                    },
                },
                {
                    "name": "VarA_LowerX_Gear",
                    "body": "VarA_XY_LowerX_Gear",
                    "origin": [KX, KY, 67.5],
                    "axis": [0, 0, 1],
                    "clamped_knob": "Lower_X_Knob",
                    "coupled_pinion": {
                        "body": "VarA_XY_Pinion_X",
                        "origin": [77.5, KY, 67.5],
                        "axis": [0, 0, 1],
                        "ratio": -1.0,
                    },
                },
            ],
        },
        "fasteners": [
            {"name": "Vise_M3_Front", "origin_xyz": [67.75, -47.5, 129.25], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Vise_M3_Mid",   "origin_xyz": [67.75, -24.0, 129.25], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "Vise_M3_Rear",  "origin_xyz": [67.75,   6.5, 129.25], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "UpperY_Ear_M3", "origin_xyz": [KX - 15.6, KY - 7.5,  121.3], "axis_dir": [0, -1, 0], "head_dia": 5.5, "shaft_len": 16.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "LowerX_Ear_M3", "origin_xyz": [KX - 11.6, KY + 6.5,  75.0],  "axis_dir": [0, 1, 0],  "head_dia": 5.5, "shaft_len": 14.0, "driver_reach_mm": 40.0, "stage": "on_microscope"},
            {"name": "ServoY_M25_FL", "origin_xyz": [34.5, -39.5, 109.1], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_Pinion_Y", "VarA_XY_OverStage_Clamp"]},
            {"name": "ServoY_M25_FR", "origin_xyz": [56.5, -39.5, 109.1], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_Pinion_Y", "VarA_XY_OverStage_Clamp"]},
            {"name": "ServoY_M25_RL", "origin_xyz": [34.5,   0.5, 109.1], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_Pinion_Y", "VarA_XY_OverStage_Clamp"]},
            {"name": "ServoY_M25_RR", "origin_xyz": [56.5,   0.5, 109.1], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_Pinion_Y", "VarA_XY_OverStage_Clamp"]},
            {"name": "PinionY_M2_F",  "origin_xyz": [45.5, -15.5, 117.7], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_OverStage_Clamp"]},
            {"name": "PinionY_M2_R",  "origin_xyz": [45.5,   0.5, 117.7], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_OverStage_Clamp"]},
            {"name": "PinionY_M2_L",  "origin_xyz": [37.5,  -7.5, 117.7], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_OverStage_Clamp"]},
            {"name": "PinionY_M2_Rt", "origin_xyz": [53.5,  -7.5, 117.7], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_OverStage_Clamp"]},
            {"name": "ServoX_M25_FL", "origin_xyz": [66.5,  -7.5,  72.1], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_Pinion_X"]},
            {"name": "ServoX_M25_FR", "origin_xyz": [88.5,  -7.5,  72.1], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_Pinion_X"]},
            {"name": "ServoX_M25_RL", "origin_xyz": [66.5,  32.5,  72.1], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_Pinion_X"]},
            {"name": "ServoX_M25_RR", "origin_xyz": [88.5,  32.5,  72.1], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 6.0, "driver_reach_mm": 40.0, "stage": "bench", "ignore_bodies": ["VarA_XY_Pinion_X"]},
            {"name": "PinionX_M2_F",  "origin_xyz": [77.5,  16.5,  63.5], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench"},
            {"name": "PinionX_M2_R",  "origin_xyz": [77.5,  32.5,  63.5], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench"},
            {"name": "PinionX_M2_L",  "origin_xyz": [69.5,  24.5,  63.5], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench"},
            {"name": "PinionX_M2_Rt", "origin_xyz": [85.5,  24.5,  63.5], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8.0, "driver_reach_mm": 40.0, "stage": "bench"},
        ],
        "assembly_paths": [
            {
                "name": "Install_UpperY_Gear",
                "bodies": ["VarA_XY_UpperY_Gear"],
                "stage_z_offset_mm": 4.5,
                "waypoints": [[0, 0, -1, 61.85, 10], [1, 0, 0, 35.0, 6]],
                "against": "microscope",
            },
            {
                "name": "Install_LowerX_Gear",
                "bodies": ["VarA_XY_LowerX_Gear"],
                "stage_z_offset_mm": 4.5,
                "waypoints": [[0, 0, -1, 15.5, 4], [1, 0, 0, 35.0, 6]],
                "against": "microscope",
                "already_installed": ["VarA_XY_UpperY_Gear"],
            },
            {
                "name": "Install_Carrier_Subassembly",
                "bodies": [
                    "VarA_XY_Carrier",
                    "VarA_XY_Pinion_Y",
                    "VarA_XY_Pinion_X",
                    "XL430_W250_T",
                    "XL430_W250_T (Ctx_Servo_X)",
                ],
                "stage_z_offset_mm": 4.5,
                "waypoints": [[0, 0, -1, 14.0, 4], [0, -1, 0, 45.0, 8]],
                "against": "microscope",
                "already_installed": ["VarA_XY_UpperY_Gear", "VarA_XY_LowerX_Gear"],
            },
            {
                "name": "Install_OverStage_Clamp",
                "bodies": ["VarA_XY_OverStage_Clamp"],
                "vector": [1, 0, 0],
                "distance_mm": 35.0,
                "steps": 6,
                "against": "all_other",
            },
        ],
        "ratio_swaps": [
            {"name": "VarA_30T_34T_Torque", "params": {"xy_motor_teeth": "30", "xy_knob_teeth": "34"}},
            {"name": "VarA_34T_30T_Speed",  "params": {"xy_motor_teeth": "34", "xy_knob_teeth": "30"}},
        ],
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_OUT} OK!")


if __name__ == "__main__":
    main()
