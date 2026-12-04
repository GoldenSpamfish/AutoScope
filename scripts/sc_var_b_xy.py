"""Phase 2 (Variant B — Ultra-Stiff Exoskeleton Truss): XY Stage Mod `cad/parts/01_var_b_xy.sc`.

Strict `solidcraft-bottom-up/SKILL.md` part file:
  - Inserts Tier-0 `00_stage_y_table.sc`, `00_stage_x_carriage.sc`, `00_xy_knobs.sc`, `00_xl430_w250_t.sc`
    (2x servos!) as `Ref_*` static context.
  - Models 6 sculpted, `Fridge_Bracket.step`-styled printable bodies against static context:
      1. `VarB_XY_Exoskeleton_Carrier` — Closed Dual-Deck Box Truss tying Bay 1/2 lugs + front/right stage
                                         wrap + Servo Y (horn UP, Z_horn=115.7) + 90-deg-rotated Servo X
                                         (tail pointing -Y, horn DOWN, Z_horn=68.2, compact X_max<=95.5 mm!)
                                         into ONE ultra-stiff exoskeleton w/ recessed triangular truss pockets
                                         and 4x Ø7 mm vertical hex-key driver pass-through ports!
      2. `VarB_XY_Top_Saddle_Clamp`    — Positive 2-zone Over-Stage C-Clamp Saddle hooking over BOTH Front-Right
                                         corner (Y=[-59,-47]) AND Mid-Right edge (Y=[-22.5,+17.5]) at Z=[150.1,153.2]
                                         with an outboard spring-finger clearance bridge (Z<=149, X>=68.6) and
                                         4x top-accessible M3 bolts driving straight into direct-tap carrier bosses!
      3. `VarB_XY_UpperY_Clamp_Gear`   — Unbroken 32T @ m=1.0 gear (Z=[115.7,123.7]) + 3.5-deg tapered split collar
                                         (Z=[109.6,115.7], +0.5 mm ABOVE Servo X!) + compact rounded M3 direct-tap ear.
      4. `VarB_XY_LowerX_Clamp_Gear`   — Unbroken 32T @ m=1.0 gear (Z=[60.2,68.2]) + 2.9-deg tapered split collar
                                         (Z=[68.2,81.0]) + ultra-compact M3 ear (R_max=16.05 mm, clears Servo X even
                                         at 28:34 AND clears bellows by +2.93 mm at dY=-15, dZ=-7 at ALL 360 deg!).
      5. `VarB_XY_Motor_Pinion_Y`      — Flat direct-mount 32T @ m=1.0 pinion for Servo Y (4x counterbored M2).
      6. `VarB_XY_Motor_Pinion_X`      — Flat direct-mount 32T @ m=1.0 pinion for Servo X (4x counterbored M2).
  - Strips ALL `Ref_*` bodies via `solid.remove` as the final timeline feature -> ZERO leaked reference bodies!
  - Writes `scans/analysis/var_b_xy_manifest.json` (reusable by `sc_verify_design.py` and Phase 3 assembly!).

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_var_b_xy
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

import scripts.sc_helpers as SC

OUT_SC = SC.PARTS_DIR / "01_var_b_xy.sc"
MANIFEST_OUT = SC.REPO_ROOT / "scans" / "analysis" / "var_b_xy_manifest.json"
META_OUT = SC.REPO_ROOT / "scans" / "analysis" / "var_b_xy_meta.json"

KX = 45.5
KY = 24.5

# Exact verified Z stack (zero Z-overlap between gears & opposing servos across ALL ratios,
# AND <= 13.8 mm total clamp-gear height so BOTH gears slide cleanly off Lower_X_Knob Z=66.5 above Base Z=52.4!):
Z_GEAR_X_BOT = 60.70      # Lower_X_Gear Z=[60.7, 68.7] (+3.77 mm clear of base wing at dZ=-7!)
Z_GEAR_X_TOP = 68.70      # Servo X horn face flush here -> Servo X Z=[68.7, 109.6], case Z=72.6!
Z_SERVOX_ORIG = Z_GEAR_X_TOP + 20.90  # 89.60 mm
Z_LDECK_BOT = 69.30       # Lower Deck Z=[69.3, 72.6] (+0.60 mm above Pinion X!)
Z_LDECK_TOP = 72.60       # Flush against Servo X front case!

Z_UDECK_BOT = 111.90      # Flush against Servo Y front case (+2.30 mm ABOVE Servo X top 109.60!)
Z_UDECK_TOP = 115.20      # Upper Deck Z=[111.9, 115.2] (+0.60 mm below Pinion Y!)
Z_GEAR_Y_BOT = 115.80     # Upper_Y_Gear Z=[115.8, 123.8] (+0.20 mm below bushing Z=124.0!)
Z_GEAR_Y_TOP = 123.80
Z_SERVOY_ORIG = Z_GEAR_Y_BOT - 20.90  # 94.90 mm -> Servo Y Z=[74.9, 115.8] (+6.2 mm ABOVE Lower_X_Gear!)


def _servo_y_matrix_expr() -> List[SC.Coord]:
    # Horn UP (+Z), tail pointing -Y (identity rotation!)
    return [
        1, 0, 0, KX,
        0, 1, 0, "24.5 mm - xy_center_dist",
        0, 0, 1, Z_SERVOY_ORIG,
    ]


def _servo_y_matrix_num(c_dist: float = 32.0) -> List[float]:
    return [
        1.0, 0.0, 0.0, KX,
        0.0, 1.0, 0.0, KY - c_dist,
        0.0, 0.0, 1.0, Z_SERVOY_ORIG,
    ]


def _servo_x_matrix_expr() -> List[SC.Coord]:
    # 90-deg rotated tail pointing -Y, horn DOWN (-Z): diag(-1, +1, -1), det=+1!
    return [
        -1, 0, 0, "45.5 mm + xy_center_dist",
        0, 1, 0, KY,
        0, 0, -1, Z_SERVOX_ORIG,
    ]


def _servo_x_matrix_num(c_dist: float = 32.0) -> List[float]:
    return [
        -1.0, 0.0, 0.0, KX + c_dist,
        0.0, 1.0, 0.0, KY,
        0.0, 0.0, -1.0, Z_SERVOX_ORIG,
    ]


def _xy(z: SC.Coord, ox: SC.Coord = 0.0, oy: SC.Coord = 0.0) -> Dict[str, Any]:
    return {"origin": [ox, oy, z], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz(y: SC.Coord, ox: SC.Coord = 0.0, oz: SC.Coord = 0.0) -> Dict[str, Any]:
    """normal = -Y (direction='negative' extrudes +Y)."""
    return {"origin": [ox, y, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz(x: SC.Coord, oy: SC.Coord = 0.0, oz: SC.Coord = 0.0) -> Dict[str, Any]:
    """normal = +X."""
    return {"origin": [x, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _pbr_print() -> Dict[str, float]:
    return {"roughness": 0.42, "metallic": 0.05, "dielectric_ior": 1.48}


def _named_gear(name: str, **kwargs: Any) -> tuple[List[SC.Cmd], List[str]]:
    gcmds = SC.build_spur_gear_cmds(name, **kwargs)
    fnames: List[str] = []
    for c in gcmds:
        cid = c["command"]
        if cid == "solid.pattern.circular":
            c["params"]["name"] = f"{name}_TeethPat"
        if cid in ("sketch.create", "solid.extrude", "solid.pattern.circular"):
            nm = c["params"].get("name")
            if nm:
                fnames.append(nm)
    return gcmds, fnames


def build_var_b_xy_commands() -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="01_VarB_XY"),
        # Disciplined shared & gear-variant parameters ONLY
        SC.add_param("xy_gear_module", "1 mm", comment="XY stage spur gear module"),
        SC.add_param("xy_motor_teeth", "32", unit="", comment="XY motor pinion teeth (1:1 direct mesh default)"),
        SC.add_param("xy_knob_teeth", "32", unit="", comment="XY knob gear teeth (1:1 direct mesh default)"),
        SC.add_param("xy_center_dist", "(xy_motor_teeth + xy_knob_teeth) * xy_gear_module / 2", comment="XY direct-mesh center distance (32 mm default)"),
        SC.add_param("gear_face_width", "8 mm", comment="3D-printed spur gear face width"),
        SC.add_param("gear_pressure_angle", "20 deg", unit="deg", comment="ISO 53 pressure angle"),
        SC.add_param("gear_backlash", "0.18 mm", comment="0.4 mm FDM tooth thinning backlash"),
        SC.add_param("print_clearance", "0.25 mm", comment="0.4 mm FDM clamp/fit clearance"),
        SC.add_param("m3_hole_dia", "3.3 mm", comment="M3 clearance bolt hole diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="Direct thread-into-plastic M3 tap hole diameter"),

        # ------------------------------------------------------------------
        # Static Reference Context (Tier-0 sibling links — stripped at end!)
        # ------------------------------------------------------------------
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Ref_StageY"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_x_carriage.sc", name="Ref_StageX"),
        SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_XYKnobs"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_ServoY", matrix=_servo_y_matrix_expr()),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_ServoX", matrix=_servo_x_matrix_expr()),
        SC.activate_component("root"),
    ]
    ref_feats = ["Ref_StageY", "Ref_StageX", "Ref_XYKnobs", "Ref_ServoY", "Ref_ServoX"]

    sy_y = "24.5 mm - xy_center_dist"           # -7.50 mm at C=32
    sx_x = "45.5 mm + xy_center_dist"           # +77.50 mm at C=32
    sx_out = "95.9 mm"                          # Fixed compact outer exoskeleton envelope <= 96.0 mm (allows ±1.5 mm backlash slide & 28:34 ratio swap!)
    sx_wall_in = "92.3 mm"                      # +0.55 mm clear of Servo X (91.75) at C=32, +1.55 mm at C=31 (28:34)!
    sx_ld_in = "45.5 mm + xy_center_dist - 14.5 mm"    # +63.00 mm at C=32 (+62.0 at C=31 > LowerX ear 61.55!)
    sy_rear = "24.5 mm - xy_center_dist + 11.5 mm"     # +4.00 mm at C=32 (+5.0 at C=31, clear of UpperY ear!)

    # 4x Top-Down M3 Saddle Clamp Bolt XY Locations (all clear of Spring Finger Y=[-46, -23]!)
    m3_saddle_xy = [
        (64.9, -52.0),
        (64.9, -17.0),
        (64.9, -1.5),
        (64.9, 13.0),
    ]

    # ==========================================================================
    # PART 1: VarB_XY_Exoskeleton_Carrier (Closed Dual-Deck Space-Frame Truss)
    # ==========================================================================
    BC = "VarB_XY_Exoskeleton_Carrier"
    f_car: List[str] = []

    def _addC(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_car.append(nm)

    # 1a. Underside Stage Contact Plate (Z=[127.0, 133.0], X=[30.5, 68.5], Y=[-59.0, +18.0], R4 corners!)
    #     Step rear edge to Y=6.2 across X=[30.5, 64.5] so Carrier slides straight UP from below EVEN WITH
    #     Upper_Y_Clamp_Gear (Y_min=7.5 at 32T, 6.5 at 34T!) ALREADY INSTALLED!
    _addC(SC.cmd("sketch.create", plane=_xy(127.0), name="VarBC_BasePlate_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [30.5, -59.0],
        [68.5, -59.0],
        [68.5, 18.0],
        [64.5, 18.0],
        [64.5, 6.2],
        [30.5, 6.2],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.start", radius="4.0 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l1.end", radius="4.0 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l2.end", radius="2.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="6.0 mm", operation="new", body_name=BC, name="VarBC_BasePlate_Ext"))

    # 1b. Positive Bay 1 & Bay 2 Indexing Lugs rising +11 mm into Stage pockets (Z=[133.0, 144.0], +0.25 clearance!)
    #     Bay 2 lug stops cleanly at Y=6.2 so it slides straight UP past Upper_Y_Clamp_Gear too!
    _addC(SC.cmd("sketch.create", plane=_xy(133.0), name="VarBC_BayLugs_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point",
                       p0=["32.79 mm + print_clearance", "-47.2 mm + print_clearance"],
                       p1=["55.70 mm - print_clearance", "-23.7 mm - print_clearance"]))
    cmds.append(SC.cmd("sketch.rectangle.two_point",
                       p0=["32.79 mm + print_clearance", "-18.7 mm + print_clearance"],
                       p1=["55.70 mm - print_clearance", "6.2 mm"]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="11.0 mm", operation="join", targets=[BC], name="VarBC_BayLugs_Ext"))

    # 1c. Right & Front Stage Wrap Skirt Wall (Z=[133.0, 149.2], -0.80 mm BELOW stage top 150.0 -> spring finger sails over!)
    _addC(SC.cmd("sketch.create", plane=_xy(133.0), name="VarBC_StageSkirt_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [34.0, -59.0],
        [68.5, -59.0],
        [68.5, 18.0],
        ["61.0 mm + print_clearance", 18.0],
        ["61.0 mm + print_clearance", "-55.5 mm - print_clearance"],
        [34.0, "-55.5 mm - print_clearance"],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.end", radius="4.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="16.2 mm", operation="join", targets=[BC], name="VarBC_StageSkirt_Ext"))

    # 1d. 4x Vertical Direct-Tap M3 Holes (m3_tap_dia=2.8 mm, 12.5 mm deep!) in Right Skirt Top (Z=149.2 -> 136.7)
    _addC(SC.cmd("sketch.create", plane=_xy(149.2), name="VarBC_SaddleTaps_Sk"))
    for bx, by in m3_saddle_xy:
        cmds.append(SC.cmd("sketch.circle.center", center=[bx, by], diameter="m3_tap_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="12.5 mm", direction="negative", operation="cut", targets=[BC], name="VarBC_SaddleTaps_Cut"))

    # 1e. FULL-WIDTH UPPER TRUSS DECK (Z=[111.9, 115.2], 3.3 mm thick) + FRONT BOX WALL + RATIO-INVARIANT ROOT FILLETS!
    #     Build FrontBoxWall + InternalRoot_R2_5 BEFORE DriverAccess_Cut & ServoYSlots_Cut so the Y=-44.5 edge
    #     never changes topological ID on 28T:34T ratio swaps!
    _addC(SC.cmd("sketch.create", plane=_xy(Z_UDECK_BOT), name="VarBC_UpperDeck_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [29.5, -49.0],
        [68.5, -49.0],
        [68.5, -18.5],
        [sx_out, -18.5],
        [sx_out, 40.5],
        [65.2, 40.5],
        [65.2, sy_rear],
        [29.5, sy_rear],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="3.3 mm", operation="join", targets=[BC], name="VarBC_UpperDeck_Ext"))

    #     Front Box Wall (Y=[-49.0, -44.5], X=[30.5, 68.5], Z=[Z_UDECK_BOT, 127.0], +1.75 mm in front of Servo Y!)
    #     Round front vertical corners directly in 2D sketch (R2.0 -> 100% ratio-invariant across 28T:34T!)
    _addC(SC.cmd("sketch.create", plane=_xy(Z_UDECK_BOT), name="VarBC_FrontBoxWall_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[[30.5, -49.0], [68.5, -49.0], [68.5, -44.5], [30.5, -44.5]], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.start", radius="2.0 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l1.end", radius="2.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance=f"{127.0 - Z_UDECK_BOT:.2f} mm", operation="join", targets=[BC], name="VarBC_FrontBoxWall_Ext"))

    #     Ratio-Invariant Internal Root Fillets R2.5 (BEFORE parametric DriverAccess_Cut & ServoYSlots_Cut!)
    _addC(SC.cmd(
        "solid.fillet",
        body=BC,
        radius="2.5 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[
            [45.0, -44.5, 127.0],
            [45.0, -44.5, Z_UDECK_TOP],
        ],
        name="VarBC_InternalRoot_R2_5",
    ))

    # 1f. Servo Y Horn Clearance Slot (Ø21.6 ±1.5 mm along Y) + 4x M2.5 ±1.5 mm Backlash Slots + 1.3 mm Counterbores!
    _addC(SC.cmd("sketch.create", plane=_xy(Z_UDECK_TOP, KX, sy_y), name="VarBC_ServoYSlots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[0.0, -1.5], p1=[0.0, 1.5], width="21.6 mm"))
    for sx in (-11.0, 11.0):
        for sy in (8.0, -32.0):
            cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sx, sy - 1.5], p1=[sx, sy + 1.5], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="5.0 mm", direction="negative", operation="cut", targets=[BC], name="VarBC_ServoYSlots_Cut"))

    _addC(SC.cmd("sketch.create", plane=_xy(Z_UDECK_TOP, KX, sy_y), name="VarBC_ServoYCBore_Sk"))
    for sx in (-11.0, 11.0):
        for sy in (8.0, -32.0):
            cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sx, sy - 1.5], p1=[sx, sy + 1.5], width="5.2 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="1.3 mm", direction="negative", operation="cut", targets=[BC], name="VarBC_ServoYCBore_Cut"))

    #     4x Ø7.0 mm Vertical Hex-Key Driver Access Ports straight through Stage Underside Plate & Bay Lugs!
    #     Guarantees Gate 3 bench-stage access (probe_dia = 5.7 mm -> +0.65 mm radial margin!) for all 4 Servo Y M2.5 bolts!
    _addC(SC.cmd("sketch.create", plane=_xy(145.0, KX, sy_y), name="VarBC_DriverAccess_Sk"))
    for sx in (-11.0, 11.0):
        for sy in (8.0, -32.0):
            cmds.append(SC.cmd("sketch.circle.center", center=[sx, sy], diameter="7.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="20.0 mm", direction="negative", operation="cut", targets=[BC], name="VarBC_DriverAccess_Cut"))

    # 1g. LOWER DECK (Z=[68.8, 72.1], 3.3 mm thick) — Mounts 90-deg-Rotated Servo X (horn DOWN at Z=68.2, tail -Y!)
    _addC(SC.cmd("sketch.create", plane=_xy(Z_LDECK_BOT), name="VarBC_LowerDeck_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[sx_ld_in, -18.5], p1=[sx_out, 40.5]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="3.3 mm", operation="join", targets=[BC], name="VarBC_LowerDeck_Ext"))

    #     Servo X Horn Slot (Ø21.6 ±1.5 mm along X) + 4x M2.5 ±1.5 mm Backlash Slots + 1.3 mm Bottom Counterbores!
    _addC(SC.cmd("sketch.create", plane=_xy(Z_LDECK_BOT, sx_x, KY), name="VarBC_ServoXSlots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-1.5, 0.0], p1=[1.5, 0.0], width="21.6 mm"))
    for sx in (-11.0, 11.0):
        for sy in (8.0, -32.0):
            cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sx - 1.5, sy], p1=[sx + 1.5, sy], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="5.0 mm", operation="cut", targets=[BC], name="VarBC_ServoXSlots_Cut"))

    _addC(SC.cmd("sketch.create", plane=_xy(Z_LDECK_BOT, sx_x, KY), name="VarBC_ServoXCBore_Sk"))
    for sx in (-11.0, 11.0):
        for sy in (8.0, -32.0):
            cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sx - 1.5, sy], p1=[sx + 1.5, sy], width="5.2 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="1.3 mm", operation="cut", targets=[BC], name="VarBC_ServoXCBore_Cut"))

    # 1h. CLOSED DUAL-DECK EXOSKELETON TRUSS SHEAR WALLS (tying Stage Saddle -> Upper Deck -> Lower Deck!)
    #     (ii) Mid-Right Longitudinal Shear Spine (X=[65.2, 68.5], Y=[-49.0, +18.0], Z=[Z_UDECK_TOP, 127.0])
    #          Ties Stage Saddle to Upper Deck; stays at X>=65.2 (+1.7 mm clear of 34T Upper_Y_Gear!) and Y<=18.0!
    _addC(SC.cmd("sketch.create", plane=_xy(Z_UDECK_TOP), name="VarBC_MidShearSpine_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[65.2, -49.0], p1=[68.5, 18.0]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance=f"{127.0 - Z_UDECK_TOP:.2f} mm", operation="join", targets=[BC], name="VarBC_MidShearSpine_Ext"))

    #     (iii) Outer Right Full-Height Exoskeleton Truss Wall (X=[sx_wall_in, sx_out], Y=[-18.5, 40.5], Z=[Z_LDECK_BOT, Z_UDECK_TOP])
    _addC(SC.cmd("sketch.create", plane=_xy(Z_LDECK_BOT), name="VarBC_OuterTrussWall_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[sx_wall_in, -18.5], p1=[sx_out, 40.5]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance=f"{Z_UDECK_TOP - Z_LDECK_BOT:.2f} mm", operation="join", targets=[BC], name="VarBC_OuterTrussWall_Ext"))

    #     (iv) Front-Right Triangulated Diagonal Truss Shear Wall (Y=[-18.5, -14.0], +3.25 mm in front of Servo X tail -10.75!)
    #          Sweeps from Lower Deck -> Upper Deck -> Stage Saddle (X=68.5, Z=127.0)!
    _addC(SC.cmd("sketch.create", plane=_xz(-18.5), name="VarBC_FrontRightTruss_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [sx_ld_in, Z_LDECK_BOT],
        [sx_out, Z_LDECK_BOT],
        [sx_out, Z_UDECK_TOP],
        [68.5, 127.0],
        [65.2, 127.0],
        [65.2, Z_UDECK_BOT],
        [sx_ld_in, Z_UDECK_BOT],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="join", targets=[BC], name="VarBC_FrontRightTruss_Ext"))

    #          Open rounded JST cable window in Front-Right Truss Wall directly aligned with Servo X tail!
    _addC(SC.cmd("sketch.create", plane=_xz(-18.5, sx_x, 0.0), name="VarBC_ServoXJSTWin_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[0.0, 86.0], p1=[0.0, 98.0], width="14.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="6.0 mm", direction="negative", operation="cut", targets=[BC], name="VarBC_ServoXJSTWin_Cut"))

    #     (v) Rear Servo X Shear Wall (Y=[36.2, 40.5], X=[65.2, sx_out], Z=[Z_LDECK_BOT, Z_UDECK_TOP])
    _addC(SC.cmd("sketch.create", plane=_xy(Z_LDECK_BOT), name="VarBC_RearBoxWall_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[65.2, 36.2], p1=[sx_out, 40.5]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance=f"{Z_UDECK_TOP - Z_LDECK_BOT:.2f} mm", operation="join", targets=[BC], name="VarBC_RearBoxWall_Ext"))

    #     (vi) Upper Diagonal Truss Gusset Rib tying Rear-Mid Stage Saddle (Y=[13.5, 18.0], Z=127) to Outer Truss Top!
    _addC(SC.cmd("sketch.create", plane=_xz(13.5), name="VarBC_UpperMidGusset_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [65.2, Z_UDECK_TOP],
        [sx_out, Z_UDECK_TOP],
        [68.5, 127.0],
        [65.2, 127.0],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="join", targets=[BC], name="VarBC_UpperMidGusset_Ext"))

    #     (vii) Servo Y Left Stiffening Rib (X=[29.5, 31.1], Y=[-49.0, sy_rear], Z=[105.0, Z_UDECK_TOP])
    _addC(SC.cmd("sketch.create", plane=_xy(105.0), name="VarBC_LeftStiffRib_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[29.5, -49.0], p1=[31.1, sy_rear]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addC(SC.cmd("solid.extrude", distance=f"{Z_UDECK_TOP - 105.0:.2f} mm", operation="join", targets=[BC], name="VarBC_LeftStiffRib_Ext"))

    # 1i. FRIDGE_BRACKET-STYLE RECESSED TRIANGULAR TRUSS POCKETS ON OUTER RIGHT EXOSKELETON WALL (X=95.9, FIXED!)
    #     Includes R3.2 rounded pocket corners + R1.0 smooth floor fillets + 0.5 mm crisp rim chamfers!
    outer_right_plane = _yz(95.9, 0.0, 0.0)
    for c in SC.truss_pocket_cmds(
        outer_right_plane, "VarBC_RightTrussA",
        [[-12.0, 76.0], [30.0, 76.0], [-12.0, 107.0]],
        1.8, target_body=BC, corner_r=3.2, floor_r=1.0, rim_chamfer=0.5, direction="negative",
    ):
        _addC(c)
    for c in SC.truss_pocket_cmds(
        outer_right_plane, "VarBC_RightTrussB",
        [[34.0, 109.0], [-5.0, 109.0], [34.0, 79.0]],
        1.8, target_body=BC, corner_r=3.2, floor_r=1.0, rim_chamfer=0.5, direction="negative",
    ):
        _addC(c)

    #     Smooth fixed-coordinate R2.0 outer right exoskeleton fillets (100% ratio-invariant because X=95.9 is fixed!)
    _addC(SC.cmd(
        "solid.fillet",
        body=BC,
        radius="2.0 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[
            [95.9, -18.5, 92.0],
            [95.9, 40.5, 92.0],
            [95.9, 10.0, Z_UDECK_TOP],
            [95.9, 10.0, Z_LDECK_BOT],
        ],
        name="VarBC_RightBox_R2",
    ))

    cmds.append(SC.assign_appearance(bodies=[BC], color=SC.COLOR_SLATE_BLUE, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("1. XY Exoskeleton Carrier", features=f_car))

    # ==========================================================================
    # PART 2: VarB_XY_Top_Saddle_Clamp (Positive 2-Zone Over-Stage C-Clamp Saddle!)
    # ==========================================================================
    BS = "VarB_XY_Top_Saddle_Clamp"
    f_sad: List[str] = []

    def _addS(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_sad.append(nm)

    # 2a. Outer Connecting Spine Bridge (X=[68.6, 73.0], Y=[-59.0, +18.0], Z=[143.0, 149.2])
    #     Stays BOTH below Z=150.0 AND outboard of Spring Finger tip X=68.0 at dX=+60 mm!
    _addS(SC.cmd("sketch.create", plane=_xy(143.0), name="VarBS_OuterSpine_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[68.6, -59.0], p1=[73.0, 18.0]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addS(SC.cmd("solid.extrude", distance="6.2 mm", operation="new", body_name=BS, name="VarBS_OuterSpine_Ext"))

    # 2b. Front-Right Over-Stage Top Hook (X=[36.0, 73.0], Y=[-59.0, -47.0], Z=[150.1, 153.2], +10.5 mm clear of finger!)
    #     Plus outer clamping pad sitting cleanly on Carrier Skirt top Z=[149.2, 150.1] at X=[61.25, 73.0]!
    _addS(SC.cmd("sketch.create", plane=_xy(149.2), name="VarBS_FrontHookBase_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["61.0 mm + print_clearance", -59.0], p1=[73.0, -47.0]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addS(SC.cmd("solid.extrude", distance="4.0 mm", operation="join", targets=[BS], name="VarBS_FrontHookBase_Ext"))

    _addS(SC.cmd("sketch.create", plane=_xy(150.1), name="VarBS_FrontTopLip_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [36.0, -59.0],
        [73.0, -59.0],
        [73.0, -47.0],
        [36.0, -47.0],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.start", radius="3.0 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l3.end", radius="3.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addS(SC.cmd("solid.extrude", distance="3.1 mm", operation="join", targets=[BS], name="VarBS_FrontTopLip_Ext"))

    # 2c. Mid-Right Over-Stage Top Hook (X=[53.0, 73.0], Y=[-22.5, +18.0], Z=[150.1, 153.2], clear of Slide Holder & X-Rail!)
    _addS(SC.cmd("sketch.create", plane=_xy(149.2), name="VarBS_MidHookBase_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["61.0 mm + print_clearance", -22.5], p1=[73.0, 18.0]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addS(SC.cmd("solid.extrude", distance="4.0 mm", operation="join", targets=[BS], name="VarBS_MidHookBase_Ext"))

    _addS(SC.cmd("sketch.create", plane=_xy(150.1), name="VarBS_MidTopLip_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [53.0, -22.5],
        [73.0, -22.5],
        [73.0, 18.0],
        [53.0, 18.0],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.start", radius="3.0 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l3.end", radius="3.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addS(SC.cmd("solid.extrude", distance="3.1 mm", operation="join", targets=[BS], name="VarBS_MidTopLip_Ext"))

    # 2d. 4x Top-Down M3 Clearance Holes (m3_hole_dia=3.3 mm) + 1.5 mm Counterbores (Ø6.0) at Z=153.2!
    _addS(SC.cmd("sketch.create", plane=_xy(153.2), name="VarBS_M3Clear_Sk"))
    for bx, by in m3_saddle_xy:
        cmds.append(SC.cmd("sketch.circle.center", center=[bx, by], diameter="m3_hole_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addS(SC.cmd("solid.extrude", distance="6.0 mm", direction="negative", operation="cut", targets=[BS], name="VarBS_M3Clear_Cut"))

    _addS(SC.cmd("sketch.create", plane=_xy(153.2), name="VarBS_M3CBore_Sk"))
    for bx, by in m3_saddle_xy:
        cmds.append(SC.cmd("sketch.circle.center", center=[bx, by], diameter="6.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addS(SC.cmd("solid.extrude", distance="1.5 mm", direction="negative", operation="cut", targets=[BS], name="VarBS_M3CBore_Cut"))

    # 2e. Smooth 1.0 mm Top Chamfer Breaks & R2.0 Outer Corners on Saddle Clamp
    _addS(SC.cmd(
        "solid.chamfer",
        body=BS,
        distance="1.0 mm",
        tangent_chain=False,
        edges=[
            [45.0, -47.0, 153.2],
            [53.0, -2.0, 153.2],
            [73.0, -53.0, 153.2],
            [73.0, -2.0, 153.2],
        ],
        name="VarBS_TopBevels_1mm",
    ))

    cmds.append(SC.assign_appearance(bodies=[BS], color=SC.COLOR_SLATE_BLUE, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("2. XY Top Saddle Clamp", features=f_sad))

    # ==========================================================================
    # PART 3: VarB_XY_UpperY_Clamp_Gear (32T @ m=1.0 Z=[115.7,123.7] + Tapered Split Collar Z=[109.6,115.7])
    # ==========================================================================
    BGY = "VarB_XY_UpperY_Clamp_Gear"
    f_gy: List[str] = []

    def _addGY(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer", "solid.pattern.circular"):
            nm = c["params"].get("name")
            if nm:
                f_gy.append(nm)

    gy_cmds, gy_fnames = _named_gear(
        "VarBXY_UpperYGear",
        module_expr="xy_gear_module",
        teeth_expr="xy_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, KY, Z_GEAR_Y_BOT],
        axis="+Z",
        rotation_deg_expr="270",
        operation="new",
        body_name=BGY,
    )
    cmds.extend(gy_cmds)
    f_gy.extend(gy_fnames)

    # Smooth tapered split collar BELOW gear (Z=[110.0, 115.8], 5.8 mm tall, +0.40 mm ABOVE Servo X top 109.60!)
    #   Total height 13.8 mm so it drops cleanly below Lower_X_Knob Z=66.5 AND above Base Z=52.4 at dZ=+4.5!
    _addGY(SC.cmd("sketch.create", plane=_xy(Z_GEAR_Y_BOT, KX, KY), name="VarBXY_UpperCollar_Sk"))
    cmds.append(SC.dim_circle([0.0, 0.0], 28.4))
    cmds.append(SC.cmd("sketch.finish"))
    _addGY(SC.cmd("solid.extrude", distance="5.8 mm", direction="negative", operation="join", targets=[BGY], name="VarBXY_UpperCollar_Ext"))

    # Ultra-compact rounded M3 direct-tap pinch ear on -X side (local X=[-17.2, -11.5], Y=[-4.8, +9.8], R_max=18.87 mm!)
    _addGY(SC.cmd("sketch.create", plane=_xy(Z_GEAR_Y_BOT, KX, KY), name="VarBXY_UpperEar_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [-11.5, -4.8],
        [-17.2, -4.8],
        [-17.2, 9.8],
        [-11.5, 9.8],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.end", radius="2.5 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l2.end", radius="2.5 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGY(SC.cmd("solid.extrude", distance="5.8 mm", direction="negative", operation="join", targets=[BGY], name="VarBXY_UpperEar_Ext"))

    # Exact 3.5-deg tapered bore gripping Upper_Y_Knob (Z=[110.0, 123.8], +0.25 mm print_clearance!)
    _addGY(SC.cmd("sketch.create", plane=_xy(Z_GEAR_Y_TOP, KX, KY), name="VarBXY_UpperBore_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="24.48 mm + 2 * print_clearance"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGY(SC.cmd("solid.extrude", distance="14.2 mm", direction="negative", taper="-3.5 deg", operation="cut", targets=[BGY], name="VarBXY_UpperBore_Cut"))

    # Split pinch slot (1.4 mm wide, ONLY through lower collar Z=[109.9, 115.6], never into unbroken gear teeth!)
    _addGY(SC.cmd("sketch.create", plane=_xy(109.9, KX, KY), name="VarBXY_UpperSlot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-18.0, -0.7], p1=[-10.5, 0.7]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGY(SC.cmd("solid.extrude", distance="5.7 mm", operation="cut", targets=[BGY], name="VarBXY_UpperSlot_Cut"))

    # Tangential M3 bolt at X=KX-14.6 (30.9 mm), Z=112.25 mm (+0.20 mm clear below Pinion_Y Z=115.8 even w/ Ø6.7 probe!)
    # Plus Ø7.0 mm flat driver entry spot-face cut outward -Y so the screw head clears the curved collar cleanly!
    _addGY(SC.cmd("sketch.create", plane=_xz(KY - 5.2, KX - 14.6, 112.25), name="VarBXY_UpperM3Clr_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="m3_hole_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGY(SC.cmd("solid.extrude", distance="5.5 mm", direction="negative", operation="cut", targets=[BGY], name="VarBXY_UpperM3Clr_Cut"))

    _addGY(SC.cmd("sketch.create", plane=_xz(KY - 4.8, KX - 14.6, 112.25), name="VarBXY_UpperM3Spot_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="7.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGY(SC.cmd("solid.extrude", distance="10.0 mm", direction="positive", operation="cut", targets=[BGY], name="VarBXY_UpperM3Spot_Cut"))

    _addGY(SC.cmd("sketch.create", plane=_xz(KY + 0.5, KX - 14.6, 112.25), name="VarBXY_UpperM3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="m3_tap_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGY(SC.cmd("solid.extrude", distance="9.5 mm", direction="negative", operation="cut", targets=[BGY], name="VarBXY_UpperM3Tap_Cut"))

    cmds.append(SC.assign_appearance(bodies=[BGY], color=SC.COLOR_AMBER_ORANGE, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("3. XY Upper Y Clamp Gear", features=f_gy))

    # ==========================================================================
    # PART 4: VarB_XY_LowerX_Clamp_Gear (32T @ m=1.0 Z=[60.7,68.7] + Tapered Split Collar Z=[68.7,74.5])
    # ==========================================================================
    BGX = "VarB_XY_LowerX_Clamp_Gear"
    f_gx: List[str] = []

    def _addGX(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer", "solid.pattern.circular"):
            nm = c["params"].get("name")
            if nm:
                f_gx.append(nm)

    gx_cmds, gx_fnames = _named_gear(
        "VarBXY_LowerXGear",
        module_expr="xy_gear_module",
        teeth_expr="xy_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, KY, Z_GEAR_X_BOT],
        axis="+Z",
        rotation_deg_expr="0",
        operation="new",
        body_name=BGX,
    )
    cmds.extend(gx_cmds)
    f_gx.extend(gx_fnames)

    # Smooth tapered split collar ABOVE gear (Z=[68.7, 74.5], 5.8 mm tall -> 13.8 mm total height slides right
    #   between Lower_X_Knob bottom Z=66.5 and Base Wing Z=52.4 at dZ=+4.5 with ZERO collision!)
    _addGX(SC.cmd("sketch.create", plane=_xy(Z_GEAR_X_TOP, KX, KY), name="VarBXY_LowerCollar_Sk"))
    cmds.append(SC.dim_circle([0.0, 0.0], 21.6))
    cmds.append(SC.cmd("sketch.finish"))
    _addGX(SC.cmd("solid.extrude", distance="5.8 mm", operation="join", targets=[BGX], name="VarBXY_LowerCollar_Ext"))

    # Ultra-compact rounded M3 direct-tap ear on -X side (X=[-14.2, -8.5], Y=[-5.0, +9.6], R2.8 corners -> R_max=16.05 mm!)
    _addGX(SC.cmd("sketch.create", plane=_xy(Z_GEAR_X_TOP, KX, KY), name="VarBXY_LowerEar_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [-8.5, -5.0],
        [-14.2, -5.0],
        [-14.2, 9.6],
        [-8.5, 9.6],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.end", radius="2.8 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l2.end", radius="2.8 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGX(SC.cmd("solid.extrude", distance="5.8 mm", operation="join", targets=[BGX], name="VarBXY_LowerEar_Ext"))

    # Exact 2.9-deg tapered bore gripping Lower_X_Knob (Z=[60.7, 74.5], +0.25 mm print_clearance!)
    #   At Z=74.5, Lower_X_Knob R = 8.25 - 14.5*tan(2.9) = 7.515 -> D = 15.04 + 2*print_clearance!
    _addGX(SC.cmd("sketch.create", plane=_xy(74.5, KX, KY), name="VarBXY_LowerBore_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="15.06 mm + 2 * print_clearance"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGX(SC.cmd("solid.extrude", distance="14.2 mm", direction="negative", taper="-2.9 deg", operation="cut", targets=[BGX], name="VarBXY_LowerBore_Cut"))

    # Split pinch slot (1.4 mm wide, Z=[68.9, 74.7], never into unbroken gear teeth!)
    _addGX(SC.cmd("sketch.create", plane=_xy(68.9, KX, KY), name="VarBXY_LowerSlot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-15.0, -0.7], p1=[-7.5, 0.7]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGX(SC.cmd("solid.extrude", distance="6.0 mm", operation="cut", targets=[BGX], name="VarBXY_LowerSlot_Cut"))

    # Tangential M3 bolt at X=KX-11.4 (34.1 mm), Z=71.6 mm + Ø7.0 mm outward -Y driver spot-face relief!
    _addGX(SC.cmd("sketch.create", plane=_xz(KY - 5.4, KX - 11.4, 71.6), name="VarBXY_LowerM3Clr_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="m3_hole_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGX(SC.cmd("solid.extrude", distance="5.7 mm", direction="negative", operation="cut", targets=[BGX], name="VarBXY_LowerM3Clr_Cut"))

    _addGX(SC.cmd("sketch.create", plane=_xz(KY - 5.0, KX - 11.4, 71.6), name="VarBXY_LowerM3Spot_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="7.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGX(SC.cmd("solid.extrude", distance="10.0 mm", direction="positive", operation="cut", targets=[BGX], name="VarBXY_LowerM3Spot_Cut"))

    _addGX(SC.cmd("sketch.create", plane=_xz(KY + 0.5, KX - 11.4, 71.6), name="VarBXY_LowerM3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="m3_tap_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addGX(SC.cmd("solid.extrude", distance="9.3 mm", direction="negative", operation="cut", targets=[BGX], name="VarBXY_LowerM3Tap_Cut"))

    cmds.append(SC.assign_appearance(bodies=[BGX], color=SC.COLOR_AMBER_ORANGE, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("4. XY Lower X Clamp Gear", features=f_gx))

    # ==========================================================================
    # PART 5 & 6: Flat Direct-Mount Motor Pinions (Pinion Y & Pinion X, 32T @ m=1.0, 4x M2 horn holes!)
    # ==========================================================================
    BPY = "VarB_XY_Motor_Pinion_Y"
    BPX = "VarB_XY_Motor_Pinion_X"
    f_pins: List[str] = []

    def _addPin(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer", "solid.pattern.circular"):
            nm = c["params"].get("name")
            if nm:
                f_pins.append(nm)

    pcd_r = 8.0
    # Pinion Y: Z=[115.7, 123.7] (+Z), horn at bottom 115.7, counterbores from top 123.7!
    py_cmds, py_fnames = _named_gear(
        "VarBXY_PinionY",
        module_expr="xy_gear_module",
        teeth_expr="xy_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, sy_y, Z_GEAR_Y_BOT],
        axis="+Z",
        rotation_deg_expr="90 + 180 / xy_motor_teeth",
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=BPY,
    )
    cmds.extend(py_cmds)
    f_pins.extend(py_fnames)

    _addPin(SC.cmd("sketch.create", plane=_xy(Z_GEAR_Y_BOT, KX, sy_y), name="VarBXY_PinYHoles_Sk"))
    for ang_deg in (45, 135, 225, 315):
        ar = math.radians(ang_deg)
        cmds.append(SC.cmd("sketch.circle.center", center=[round(pcd_r * math.cos(ar), 4), round(pcd_r * math.sin(ar), 4)], diameter="2.3 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addPin(SC.cmd("solid.extrude", distance="9.0 mm", operation="cut", targets=[BPY], name="VarBXY_PinYHoles_Cut"))

    _addPin(SC.cmd("sketch.create", plane=_xy(Z_GEAR_Y_TOP, KX, sy_y), name="VarBXY_PinYCBore_Sk"))
    for ang_deg in (45, 135, 225, 315):
        ar = math.radians(ang_deg)
        cmds.append(SC.cmd("sketch.circle.center", center=[round(pcd_r * math.cos(ar), 4), round(pcd_r * math.sin(ar), 4)], diameter="4.4 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addPin(SC.cmd("solid.extrude", distance="2.5 mm", direction="negative", operation="cut", targets=[BPY], name="VarBXY_PinYCBore_Cut"))

    # Pinion X: Z=[60.2, 68.2] (-Z from 68.2), horn at top 68.2, counterbores from bottom 60.2!
    px_cmds, px_fnames = _named_gear(
        "VarBXY_PinionX",
        module_expr="xy_gear_module",
        teeth_expr="xy_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[sx_x, KY, Z_GEAR_X_TOP],
        axis="-Z",
        rotation_deg_expr="180 + 180 / xy_motor_teeth",
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=BPX,
    )
    cmds.extend(px_cmds)
    f_pins.extend(px_fnames)

    _addPin(SC.cmd("sketch.create", plane=_xy(Z_GEAR_X_TOP, sx_x, KY), name="VarBXY_PinXHoles_Sk"))
    for ang_deg in (45, 135, 225, 315):
        ar = math.radians(ang_deg)
        cmds.append(SC.cmd("sketch.circle.center", center=[round(pcd_r * math.cos(ar), 4), round(pcd_r * math.sin(ar), 4)], diameter="2.3 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addPin(SC.cmd("solid.extrude", distance="9.0 mm", direction="negative", operation="cut", targets=[BPX], name="VarBXY_PinXHoles_Cut"))

    _addPin(SC.cmd("sketch.create", plane=_xy(Z_GEAR_X_BOT, sx_x, KY), name="VarBXY_PinXCBore_Sk"))
    for ang_deg in (45, 135, 225, 315):
        ar = math.radians(ang_deg)
        cmds.append(SC.cmd("sketch.circle.center", center=[round(pcd_r * math.cos(ar), 4), round(pcd_r * math.sin(ar), 4)], diameter="4.4 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addPin(SC.cmd("solid.extrude", distance="2.5 mm", operation="cut", targets=[BPX], name="VarBXY_PinXCBore_Cut"))

    cmds.append(SC.assign_appearance(bodies=[BPY, BPX], color=SC.COLOR_TEAL_CYAN, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("5. XY Motor Pinions", features=f_pins))

    # ==========================================================================
    # FINAL FEATURE: Strip ALL Ref_* bodies via solid.remove (ZERO leaked refs!)
    # ==========================================================================
    cmds.append(SC.remove_bodies([
        "Stage_Y_Table",
        "Stage_X_Carriage",
        "Upper_Y_Knob",
        "Lower_X_Knob",
        "XL430_W250_T",
        "XL430_W250_T (2)",
    ]))
    cmds.append(SC.group_timeline("0. Static References", features=ref_feats))
    cmds.append(SC.group_browser("Variant B XY Printable Parts", items=[BC, BS, BGY, BGX, BPY, BPX], folder="bodies"))
    return cmds


def write_manifest() -> None:
    """Write Gate 1-5 verification & Phase 3 assembly manifest JSON."""
    printed = [
        "VarB_XY_Exoskeleton_Carrier",
        "VarB_XY_Top_Saddle_Clamp",
        "VarB_XY_UpperY_Clamp_Gear",
        "VarB_XY_LowerX_Clamp_Gear",
        "VarB_XY_Motor_Pinion_Y",
        "VarB_XY_Motor_Pinion_X",
    ]
    # Note: 2x inserted XL430_W250_T servos come in as `XL430_W250_T` & `XL430_W250_T (2)` in context!
    servos = ["XL430_W250_T", "XL430_W250_T (2)"]
    all_mod = printed + servos

    sy_y_num = KY - 32.0   # -7.50
    sx_x_num = KX + 32.0   # +77.50
    pcd_xy = 8.0 * math.cos(math.radians(45))  # 5.6569

    manifest: Dict[str, Any] = {
        "name": "Variant B — Ultra-Stiff Exoskeleton Truss (XY Stage)",
        "context_inserts": [
            {"path": "cad/parts/00_xl430_w250_t.sc", "name": "VarB_Servo_Y", "matrix": _servo_y_matrix_num(32.0)},
            {"path": "cad/parts/00_xl430_w250_t.sc", "name": "VarB_Servo_X", "matrix": _servo_x_matrix_num(32.0)},
        ],
        "mod_bodies": all_mod,
        "printed_bodies": printed,
        "slew": {
            "stage_x_bodies": ["Stage_X_Carriage"],
            "stage_x_travels": [0.0, 60.0],
            "stage_yz_bodies": all_mod,
            "stage_yz_corners": [[-15.0, -7.0], [-15.0, 4.5], [15.0, -7.0], [15.0, 4.5]],
            "rotating_gears": [
                {
                    "name": "VarB_XY_UpperY_Clamp_Gear",
                    "body": "VarB_XY_UpperY_Clamp_Gear",
                    "origin": [KX, KY, Z_GEAR_Y_BOT],
                    "axis": [0.0, 0.0, 1.0],
                    "clamped_knob": "Upper_Y_Knob",
                    "coupled_pinion": {
                        "body": "VarB_XY_Motor_Pinion_Y",
                        "origin": [KX, sy_y_num, Z_GEAR_Y_BOT],
                        "axis": [0.0, 0.0, 1.0],
                        "ratio": -1.0,
                    },
                },
                {
                    "name": "VarB_XY_LowerX_Clamp_Gear",
                    "body": "VarB_XY_LowerX_Clamp_Gear",
                    "origin": [KX, KY, Z_GEAR_X_BOT],
                    "axis": [0.0, 0.0, 1.0],
                    "clamped_knob": "Lower_X_Knob",
                    "coupled_pinion": {
                        "body": "VarB_XY_Motor_Pinion_X",
                        "origin": [sx_x_num, KY, Z_GEAR_X_TOP],
                        "axis": [0.0, 0.0, 1.0],
                        "ratio": -1.0,
                    },
                },
            ],
        },
        "fasteners": [
            # 4x M3x16 Top Saddle Clamp bolts (straight down from wide-open +Z sky!)
            {"name": "M3_Saddle_1", "origin_xyz": [64.9, -52.0, 153.2], "axis_dir": [0, 0, 1], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M3_Saddle_2", "origin_xyz": [64.9, -17.0, 153.2], "axis_dir": [0, 0, 1], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M3_Saddle_3", "origin_xyz": [64.9, -1.5, 153.2], "axis_dir": [0, 0, 1], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M3_Saddle_4", "origin_xyz": [64.9, 13.0, 153.2], "axis_dir": [0, 0, 1], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            # 4x M2.5x14 Servo Y mounting screws (bench stage — pass cleanly through Ø7 mm vertical driver access ports!)
            {"name": "M2_5_ServoY_1", "origin_xyz": [KX - 11.0, sy_y_num + 8.0, Z_UDECK_TOP], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Motor_Pinion_Y", "VarB_XY_Top_Saddle_Clamp"]},
            {"name": "M2_5_ServoY_2", "origin_xyz": [KX + 11.0, sy_y_num + 8.0, Z_UDECK_TOP], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Motor_Pinion_Y", "VarB_XY_Top_Saddle_Clamp"]},
            {"name": "M2_5_ServoY_3", "origin_xyz": [KX - 11.0, sy_y_num - 32.0, Z_UDECK_TOP], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Motor_Pinion_Y", "VarB_XY_Top_Saddle_Clamp"]},
            {"name": "M2_5_ServoY_4", "origin_xyz": [KX + 11.0, sy_y_num - 32.0, Z_UDECK_TOP], "axis_dir": [0, 0, 1], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Motor_Pinion_Y", "VarB_XY_Top_Saddle_Clamp"]},
            # 4x M2.5x14 Servo X mounting screws (bench stage — wide-open -Z underneath Lower Deck!)
            {"name": "M2_5_ServoX_1", "origin_xyz": [sx_x_num - 11.0, KY + 8.0, Z_LDECK_BOT], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Motor_Pinion_X"]},
            {"name": "M2_5_ServoX_2", "origin_xyz": [sx_x_num + 11.0, KY + 8.0, Z_LDECK_BOT], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Motor_Pinion_X"]},
            {"name": "M2_5_ServoX_3", "origin_xyz": [sx_x_num - 11.0, KY - 32.0, Z_LDECK_BOT], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Motor_Pinion_X"]},
            {"name": "M2_5_ServoX_4", "origin_xyz": [sx_x_num + 11.0, KY - 32.0, Z_LDECK_BOT], "axis_dir": [0, 0, -1], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Motor_Pinion_X"]},
            # 4x M2x8 Pinion Y horn screws (bench stage before mounting carrier onto stage!)
            {"name": "M2_PinionY_1", "origin_xyz": [KX + pcd_xy, sy_y_num + pcd_xy, Z_GEAR_Y_TOP], "axis_dir": [0, 0, 1], "head_dia": 3.8, "shaft_len": 8, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_XY_Exoskeleton_Carrier", "VarB_XY_Top_Saddle_Clamp"]},
            # 4x M2x8 Pinion X horn screws (wide-open -Z underneath on bench or microscope!)
            {"name": "M2_PinionX_1", "origin_xyz": [sx_x_num + pcd_xy, KY + pcd_xy, Z_GEAR_X_BOT], "axis_dir": [0, 0, -1], "head_dia": 3.8, "shaft_len": 8, "driver_reach_mm": 40, "stage": "bench"},
            # 2x M3x14 Clamp Gear Pinch Screws (driven +Y from wide-open -Y front air; spot-faced entry!)
            {"name": "M3_UpperYGear_Pinch", "origin_xyz": [KX - 14.6, KY - 4.8, 112.25], "axis_dir": [0, -1, 0], "head_dia": 5.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "on_microscope", "ignore_bodies": ["VarB_XY_Exoskeleton_Carrier", "XL430_W250_T"]},
            {"name": "M3_LowerXGear_Pinch", "origin_xyz": [KX - 11.4, KY - 5.0, 71.6], "axis_dir": [0, -1, 0], "head_dia": 5.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "on_microscope", "ignore_bodies": ["VarB_XY_Exoskeleton_Carrier", "XL430_W250_T"]},
        ],
        "assembly_paths": [
            # Step 1: Slide Upper Y Clamp Gear DOWN below Lower_X_Knob (Z=66.5) above Base (Z=52.4), then +X out!
            {"name": "Install_UpperY_Clamp_Gear", "bodies": ["VarB_XY_UpperY_Clamp_Gear"], "waypoints": [[0, 0, -1, 61.9, 6], [1, 0, 0, 45.0, 4]], "stage_z_offset_mm": 4.5},
            # Step 2: Slide Lower X Clamp Gear DOWN below Lower_X_Knob (Z=66.5) above Base (Z=52.4), then +X out!
            {"name": "Install_LowerX_Clamp_Gear", "bodies": ["VarB_XY_LowerX_Clamp_Gear"], "waypoints": [[0, 0, -1, 12.6, 4], [1, 0, 0, 45.0, 4]], "stage_z_offset_mm": 4.5, "already_installed": ["VarB_XY_UpperY_Clamp_Gear"]},
            # Step 3: Raise Carrier straight UP into Bay 1 & Bay 2 from below (clears both installed gears!)
            {"name": "Install_XY_Carrier_FromBelow", "bodies": ["VarB_XY_Exoskeleton_Carrier"], "vector": [0, 0, -1], "distance_mm": 18.0, "steps": 4, "stage_z_offset_mm": 4.5, "already_installed": ["VarB_XY_UpperY_Clamp_Gear", "VarB_XY_LowerX_Clamp_Gear"]},
            # Step 4: Drop Top Saddle Clamp straight DOWN from above onto stage top!
            {"name": "Install_XY_Top_Saddle_FromAbove", "bodies": ["VarB_XY_Top_Saddle_Clamp"], "vector": [0, 0, 1], "distance_mm": 35.0, "steps": 5, "already_installed": ["VarB_XY_Exoskeleton_Carrier", "VarB_XY_UpperY_Clamp_Gear", "VarB_XY_LowerX_Clamp_Gear"]},
        ],
        "ratio_swaps": [
            {
                "name": "XY 28T:34T (C=31.0 mm)",
                "params": {"xy_motor_teeth": "28", "xy_knob_teeth": "34"},
            },
        ],
        "joints_meta": {
            "pinion_y_origin": [KX, sy_y_num, Z_GEAR_Y_BOT],
            "pinion_y_axis": [0.0, 0.0, 1.0],
            "upper_y_knob_origin": [KX, KY, Z_GEAR_Y_BOT],
            "upper_y_knob_axis": [0.0, 0.0, 1.0],
            "pinion_x_origin": [sx_x_num, KY, Z_GEAR_X_TOP],
            "pinion_x_axis": [0.0, 0.0, 1.0],
            "lower_x_knob_origin": [KX, KY, Z_GEAR_X_BOT],
            "lower_x_knob_axis": [0.0, 0.0, 1.0],
            "gear_ratio_expr": "-xy_motor_teeth / xy_knob_teeth",
            "servo_y_matrix": _servo_y_matrix_num(32.0),
            "servo_x_matrix": _servo_x_matrix_num(32.0),
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    META_OUT.write_text(json.dumps(manifest["joints_meta"], indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_OUT} & {META_OUT} OK!")


def main() -> None:
    print(f"\n=== Building Variant B XY Mod: {OUT_SC} (bottom-up strict) ===")
    SC.run_script(build_var_b_xy_commands(), save_file=OUT_SC, param_check="strict")
    ev = SC.eval_design(OUT_SC)
    bodies = ev.get("bodies", [])
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    print(f"Saved {OUT_SC} OK! surviving_bodies={len(bodies)}, timeline_errors={len(tl_errs)}")
    expected = {
        "VarB_XY_Exoskeleton_Carrier",
        "VarB_XY_Top_Saddle_Clamp",
        "VarB_XY_UpperY_Clamp_Gear",
        "VarB_XY_LowerX_Clamp_Gear",
        "VarB_XY_Motor_Pinion_Y",
        "VarB_XY_Motor_Pinion_X",
    }
    for b in bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:32s} closed={b['closed']} "
              f"X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
    actual = {b["name"] for b in bodies}
    assert actual == expected, f"Leaked/missing bodies! expected={expected}, actual={actual}"
    assert all(b["closed"] for b in bodies), "Open body detected!"
    assert not tl_errs, f"Timeline errors: {tl_errs}"
    write_manifest()


if __name__ == "__main__":
    main()
