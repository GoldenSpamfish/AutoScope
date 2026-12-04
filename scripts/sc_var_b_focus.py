"""Phase 2 (Variant B — Ultra-Stiff Exoskeleton Truss): Focus Mod `cad/parts/01_var_b_focus.sc`.

Strict `solidcraft-bottom-up/SKILL.md` part file:
  - Inserts Tier-0 `00_microscope_frame.sc`, `00_focus_knobs.sc`, `00_xl430_w250_t.sc` as `Ref_*` static context.
  - Models 4 sculpted, `Fridge_Bracket.step`-styled printable bodies against static context:
      1. `VarB_Focus_Exoskeleton_Left`   — Full-height 360-deg upper-spine collar + monocoque servo truss w/ recessed
                                           triangular pockets + curved lower C-arch footing bracing lower neck below
                                           coarse knob (Z=[53.5, 72.0], +4.35 mm radial clearance around coarse knob!).
      2. `VarB_Focus_Exoskeleton_Right`  — Matching 360-deg upper-spine right half + full-height rear spine strap w/
                                           recessed truss pocket + lower footing bridge + 5x counterbored M3 bolts +
                                           smooth snap-in rear TTL cable C-clip.
      3. `VarB_Focus_FineKnob_Clamp_Gear`— Unbroken 36T @ m=1.25 involute gear + 3.7-deg tapered split pinch collar +
                                           compact rounded M3 direct-tap ear (clears servo & C-arch at ALL 360 deg!).
      4. `VarB_Focus_Motor_Pinion`       — Flat direct-mount 24T @ m=1.25 pinion w/ 4x counterbored M2 horn holes.
  - Strips ALL `Ref_*` bodies via `solid.remove` as the final timeline feature -> ZERO leaked reference bodies!
  - Writes `scans/analysis/var_b_focus_manifest.json` (reusable by `sc_verify_design.py` and Phase 3 assembly!).

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_var_b_focus
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

import scripts.sc_helpers as SC

OUT_SC = SC.PARTS_DIR / "01_var_b_focus.sc"
MANIFEST_OUT = SC.REPO_ROOT / "scans" / "analysis" / "var_b_focus_manifest.json"
META_OUT = SC.REPO_ROOT / "scans" / "analysis" / "var_b_focus_meta.json"

AXIS_Y = 90.5
AXIS_Z = 98.0

# Exact rigid 3x4 transform placing `00_xl430_w250_t.sc` (XL430_W250_T) for Left Fine Focus:
#   X_local -> +Y_world, Y_local -> -Z_world, Z_local -> -X_world (det(R) = +1!)
#   Horn face (Z_local=+20.90) at X = -65.40; Front case (Z_local=+17.00) at X = -61.50;
#   Rear idler (Z_local=-20.00) at X = -24.50; Y = [76.25, 104.75]; Z = [98+C-11.25, 98+C+35.25].
SERVO_X_ORIG = -44.50
SERVO_Y_ORIG = AXIS_Y
SERVO_Z_DEFAULT = AXIS_Z + 37.50  # 135.50 mm at 24T:36T @ m=1.25


def _servo_matrix_expr() -> List[SC.Coord]:
    return [
        0, 0, -1, SERVO_X_ORIG,
        1, 0, 0, SERVO_Y_ORIG,
        0, -1, 0, "98 mm + focus_center_dist",
    ]


def _servo_matrix_numeric(center_dist: float = 37.5) -> List[float]:
    return [
        0.0, 0.0, -1.0, SERVO_X_ORIG,
        1.0, 0.0, 0.0, SERVO_Y_ORIG,
        0.0, -1.0, 0.0, AXIS_Z + center_dist,
    ]


def _xy(z: SC.Coord, ox: SC.Coord = 0.0, oy: SC.Coord = 0.0) -> Dict[str, Any]:
    return {"origin": [ox, oy, z], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _yz(x: SC.Coord, oy: SC.Coord = 0.0, oz: SC.Coord = 0.0, flip_x: bool = False) -> Dict[str, Any]:
    """Plane perpendicular to X: normal = +X (default) or -X (flip_x=True)."""
    if flip_x:
        return {"origin": [x, oy, oz], "x_dir": [0.0, -1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}
    return {"origin": [x, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _xz(y: SC.Coord, ox: SC.Coord = 0.0, oz: SC.Coord = 0.0) -> Dict[str, Any]:
    """Plane perpendicular to Y: x_dir=+X, y_dir=+Z -> normal = -Y (direction='negative' extrudes +Y!)."""
    return {"origin": [ox, y, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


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


def build_var_b_focus_commands() -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="01_VarB_Focus"),
        # Disciplined shared & gear-variant parameters ONLY
        SC.add_param("focus_gear_module", "1.25 mm", comment="Left fine focus spur gear module"),
        SC.add_param("focus_motor_teeth", "24", unit="", comment="Focus motor pinion teeth (1.5:1 default)"),
        SC.add_param("focus_knob_teeth", "36", unit="", comment="Focus knob gear teeth (1.5:1 default)"),
        SC.add_param("focus_center_dist", "(focus_motor_teeth + focus_knob_teeth) * focus_gear_module / 2", comment="Focus center distance (37.5 mm default)"),
        SC.add_param("gear_face_width", "8 mm", comment="3D-printed spur gear face width"),
        SC.add_param("gear_pressure_angle", "20 deg", unit="deg", comment="ISO 53 pressure angle"),
        SC.add_param("gear_backlash", "0.18 mm", comment="0.4 mm FDM tooth thinning backlash"),
        SC.add_param("print_clearance", "0.25 mm", comment="0.4 mm FDM clamp/fit clearance"),
        SC.add_param("m3_hole_dia", "3.3 mm", comment="M3 clearance bolt hole diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="Direct thread-into-plastic M3 tap hole diameter"),

        # ------------------------------------------------------------------
        # Static Reference Context (Tier-0 sibling links — stripped at end!)
        # ------------------------------------------------------------------
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Ref_MicroscopeFrame"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Ref_FocusKnobs"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_FocusServo", matrix=_servo_matrix_expr()),
        SC.activate_component("root"),
    ]
    ref_feats = ["Ref_MicroscopeFrame", "Ref_FocusKnobs", "Ref_FocusServo"]

    # Shared parametric expressions against Tier-0 00_microscope_frame.sc:
    #   Lower neck:  X=[-21.0, +21.0], Y=[62.0, 113.0], Z=[52.5, 155.0]
    #   Upper spine: X=[-17.0, +17.0], Y=[77.35, 115.85], Z=[155.0, 186.5]
    #   Z-stop:      (0, 70.0, Z=[155.05, 171.55], OD=7.5 -> Y=[66.25, 73.75], X=[-3.75, +3.75])
    x_sp_l = "-17 mm - print_clearance"           # -17.25
    x_sp_r = "17 mm + print_clearance"            # +17.25
    x_sp_lo = "-17 mm - print_clearance - 5.5 mm" # -22.75 (+1.75 clear of servo rear -24.50!)
    x_sp_ro = "17 mm + print_clearance + 5.5 mm"  # +22.75
    x_nk_l = "-21 mm - print_clearance"           # -21.25
    x_nk_lo = "-21 mm - print_clearance - 6 mm"   # -27.25
    x_nk_r = "21 mm + print_clearance"            # +21.25
    x_nk_ro = "21 mm + print_clearance + 5.5 mm"  # +26.75
    y_sp_f = "77.35 mm - print_clearance"         # 77.10
    y_sp_fo = "71.0 mm"                           # 6.1 mm front bridge wall thickness!
    y_sp_r = "115.85 mm + print_clearance"        # 116.10
    y_nk_r = "113 mm + print_clearance"           # 113.25
    z_servo = "98 mm + focus_center_dist"         # 135.50 at C=37.5
    z_plate_bot = "98 mm + focus_center_dist - 15 mm"   # 120.50 (+7.5 clear of fine collar)
    z_plate_top = "98 mm + focus_center_dist + 45.5 mm" # 181.00 (at C=37.5; 183.5 at C=40)
    z_roof_bot = "98 mm + focus_center_dist + 39.5 mm"  # 175.00 (+4.25 clear above servo top 170.75)

    # ==========================================================================
    # PART 1: VarB_Focus_Exoskeleton_Left (360-deg Upper Spine + Servo Truss + Lower C-Arch Footing)
    # ==========================================================================
    BL = "VarB_Focus_Exoskeleton_Left"
    f_left: List[str] = []

    def _addL(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_left.append(nm)

    # 1a. TRUE 360-DEG UPPER SPINE COLLAR (Left Half: Z=[155.5, 185.0], wraps Front+Left+Rear of 34x38.5 spine!)
    #     Solid front bridge & direct-tap front M3 boss at Z=[173.0, 185.0] (100% ABOVE Z-stop top 171.55!),
    #     plus arched Z-stop clearance relief X=[-6.0, 0.0] below Z=173.0!
    _addL(SC.cmd("sketch.create", plane=_xy(155.5), name="VarBL_UpperCollar_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [x_sp_lo, y_sp_fo],      # 0: front-left outer
        ["-1.0 mm", y_sp_fo],    # 1: front bridge gap (-1..+1)
        ["-1.0 mm", y_sp_f],     # 2: front spine face
        [x_sp_l, y_sp_f],        # 3: spine front-left corner
        [x_sp_l, y_sp_r],        # 4: spine rear-left corner
        ["-1.0 mm", y_sp_r],     # 5: rear bridge gap
        ["-1.0 mm", "134.5 mm"], # 6: rear M3 direct-tap boss right (12 mm engagement!)
        ["-13.5 mm", "134.5 mm"],# 7: rear M3 direct-tap boss left
        ["-13.5 mm", "124.5 mm"],# 8: rear spine step
        [x_sp_lo, "124.5 mm"],   # 9: rear-left outer
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="29.5 mm", operation="new", body_name=BL, name="VarBL_UpperCollar_Ext"))

    # Cut clean Z-stop thumbscrew finger relief on front lower band (Z=[155.5, 173.0], X=[-7.5, 0.0])
    _addL(SC.cmd("sketch.create", plane=_xy(155.5), name="VarBL_ZStopRelief_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["-7.5 mm", "68.0 mm"], p1=["0.0 mm", "78.0 mm"]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="17.5 mm", operation="cut", targets=[BL], name="VarBL_ZStopRelief_Cut"))

    # Front M3 Direct-Tap Clamping Ear on solid upper bridge (Z=[173.0, 185.0], X=[-14.0, -1.0], Y=[62.5, 71.5])
    _addL(SC.cmd("sketch.create", plane=_xy(173.0), name="VarBL_FrontEar_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        ["-14.0 mm", "62.5 mm"],
        ["-1.0 mm", "62.5 mm"],
        ["-1.0 mm", "71.5 mm"],
        ["-14.0 mm", "71.5 mm"],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.start", radius="2.5 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="12.0 mm", operation="join", targets=[BL], name="VarBL_FrontEar_Ext"))

    # 1b. LOWER NECK CHEEK & CONTINUOUS REAR SPINE BACKBONE (Z=[53.5, 155.5], hugs 42x51 lower neck + C-arch footing!)
    #     Step 1: Upper-lower neck bridge + rear M3 boss column (Z=[124.0, 155.5])
    _addL(SC.cmd("sketch.create", plane=_xy(124.0), name="VarBL_MidBackbone_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [x_nk_lo, "109.0 mm"],
        [x_nk_l, "109.0 mm"],
        [x_nk_l, y_nk_r],
        [x_sp_l, y_nk_r],
        [x_sp_l, y_sp_r],
        ["-1.0 mm", y_sp_r],
        ["-1.0 mm", "134.5 mm"],
        ["-13.5 mm", "134.5 mm"],
        ["-13.5 mm", "124.5 mm"],
        [x_nk_lo, "124.5 mm"],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="31.5 mm", operation="join", targets=[BL], name="VarBL_MidBackbone_Ext"))

    #     Step 2: Shoulder Hook Lip bridging left upper spine to front lower neck cheek (Z=[155.5, 162.0])
    #     Keep Y >= 70.5 (+1.0 mm clear of Stage_Y_Table at max rear slew dY=+15 -> Y=69.5!) and X >= x_sp_lo!
    _addL(SC.cmd("sketch.create", plane=_xy(155.5), name="VarBL_ShoulderDeck_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[x_sp_lo, "70.5 mm"], p1=[x_sp_l, "124.5 mm"]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="6.5 mm", operation="join", targets=[BL], name="VarBL_ShoulderDeck_Ext"))

    #     Step 3: Lower Neck Front Cheek Pad (Z=[124.0, 155.5], Y=[70.5, 75.0], +1.0 mm clear of Stage @ dY=+15, +1.25 clear of Servo!)
    _addL(SC.cmd("sketch.create", plane=_xy(124.0), name="VarBL_FrontCheek_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[x_nk_lo, "70.5 mm"], p1=[x_nk_l, "75.0 mm"]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="31.5 mm", operation="join", targets=[BL], name="VarBL_FrontCheek_Ext"))

    #     Step 4: CURVED LOWER C-ARCH EXOSKELETON FOOTING (Z=[53.5, 124.0], sweeps behind Coarse Knob w/ R_in=27.5 mm!)
    #     Rear spine wall from Z=53.5 to Z=124.0 at Y=[118.0, 124.5] (118.0 - 90.5 = 27.5 mm -> +4.35 mm clear of Coarse!)
    _addL(SC.cmd("sketch.create", plane=_xy(53.5), name="VarBL_LowerSpineCArch_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [x_nk_lo, "118.0 mm"],
        ["-1.0 mm", "118.0 mm"],
        ["-1.0 mm", "124.5 mm"],
        [x_nk_lo, "124.5 mm"],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="70.5 mm", operation="join", targets=[BL], name="VarBL_LowerSpineCArch_Ext"))

    #     Lower Footing Cradle hugging lower neck below Coarse Knob (Z=[53.5, 72.0], +1.0 mm above base, +2.85 below Coarse!)
    #     PLUS lower rear M3 direct-tap boss (Y=[124.5, 134.5], X=[-13.5, -1.0], Z=[53.5, 72.0])!
    _addL(SC.cmd("sketch.create", plane=_xy(53.5), name="VarBL_LowerFootCradle_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [x_nk_lo, "67.0 mm"],
        [x_nk_l, "67.0 mm"],
        [x_nk_l, y_nk_r],
        [x_sp_l, y_nk_r],
        [x_sp_l, y_sp_r],
        ["-1.0 mm", y_sp_r],
        ["-1.0 mm", "134.5 mm"],
        ["-13.5 mm", "134.5 mm"],
        ["-13.5 mm", "124.5 mm"],
        [x_nk_lo, "124.5 mm"],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="18.5 mm", operation="join", targets=[BL], name="VarBL_LowerFootCradle_Ext"))

    # 1c. SCULPTED MONOCOQUE SERVO BOX + CURVED C-ARCH REAR TRUSS STRUT (Fridge_Bracket.step Aesthetic!)
    #     Front Triangulated Truss Shear Web (Y=[70.5, 75.0], 4.5 mm wall: +1.0 mm clear of Stage @ dY=+15, +1.25 mm clear of Servo!)
    #     Flush top with z_plate_top (clean seamless transition into TopRoof — zero step ridge!)
    _addL(SC.cmd("sketch.create", plane=_xz(70.5), name="VarBL_FrontShearWeb_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        ["-64.8 mm", z_plate_bot],
        ["-22.5 mm", "124.0 mm"],
        ["-22.5 mm", z_plate_top],
        ["-64.8 mm", z_plate_top],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="join", targets=[BL], name="VarBL_FrontShearWeb_Ext"))

    #     Rear Full-Height Sweeping C-Arch Truss Shear Web (Y=[118.0, 124.5], sweeps from Roof ALL THE WAY DOWN to Lower Footing!)
    #     Stays at Y>=118.0 (+4.35 mm behind Coarse Knob, +3.75 mm behind 36T gear, +1.25 mm behind 40T gear!)
    _addL(SC.cmd("sketch.create", plane=_xz(118.0), name="VarBL_RearCArchWeb_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        ["-64.8 mm", z_plate_bot],
        ["-55.0 mm", "108.0 mm"],
        ["-27.0 mm", "66.0 mm"],
        ["-22.5 mm", "53.5 mm"],
        ["-22.5 mm", z_plate_top],
        ["-64.8 mm", z_plate_top],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="6.5 mm", direction="negative", operation="join", targets=[BL], name="VarBL_RearCArchWeb_Ext"))

    #     Top Monocoque Truss Roof (Z=[z_roof_bot, z_plate_top], Y=[70.5, 124.5], tracks focus_center_dist!)
    _addL(SC.cmd("sketch.create", plane=_xy(z_roof_bot), name="VarBL_TopRoof_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["-64.8 mm", "70.5 mm"], p1=[x_sp_lo, "124.5 mm"]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="6.0 mm", operation="join", targets=[BL], name="VarBL_TopRoof_Ext"))

    #     JST Cable Relief Cutout on Top Roof directly above Servo rear tail (X=[-46, -28], Y=[83, 98])
    _addL(SC.cmd("sketch.create", plane=_xy(z_roof_bot), name="VarBL_CablePass_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-43.0, 90.5], p1=[-31.0, 90.5], width="13.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="8.0 mm", operation="cut", targets=[BL], name="VarBL_CablePass_Cut"))

    #     Servo Front Mounting Plate (X=[-64.8, -61.5], 3.3 mm thick, +0.60 mm clear of gears at -65.40!)
    #     Smooth sculpted side contour connecting FrontShearWeb (Y=70.5) to RearCArchWeb (Y=124.5)!
    _addL(SC.cmd("sketch.create", plane=_yz(-64.8, 0.0, 0.0), name="VarBL_ServoPlate_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        ["70.5 mm", z_plate_bot],
        ["124.5 mm", z_plate_bot],
        ["124.5 mm", z_plate_top],
        ["70.5 mm", z_plate_top],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="3.3 mm", operation="join", targets=[BL], name="VarBL_ServoPlate_Ext"))

    #     Parametric Horn Slot (Ø22.0 ± 2.5 mm along Z) + 4x M2.5 ±2.5 mm Backlash Slots + 1.3 mm Counterbores!
    _addL(SC.cmd("sketch.create", plane=_yz(-64.8, AXIS_Y, z_servo), name="VarBL_ServoSlots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[0.0, -2.5], p1=[0.0, 2.5], width="22.0 mm"))
    for sy in (-11.0, 11.0):
        for sz in (-8.0, 32.0):
            cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sy, sz - 2.5], p1=[sy, sz + 2.5], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="5.0 mm", operation="cut", targets=[BL], name="VarBL_ServoSlots_Cut"))

    _addL(SC.cmd("sketch.create", plane=_yz(-64.8, AXIS_Y, z_servo), name="VarBL_ServoCBore_Sk"))
    for sy in (-11.0, 11.0):
        for sz in (-8.0, 32.0):
            cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[sy, sz - 2.5], p1=[sy, sz + 2.5], width="5.2 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="1.3 mm", operation="cut", targets=[BL], name="VarBL_ServoCBore_Cut"))

    # 1d. FRIDGE_BRACKET-STYLE RECESSED TRIANGULAR TRUSS POCKETS (on Front Web & Rear C-Arch Web!)
    #     Front Web Recessed Triangular Pocket (plane Y=70.5, normal=-Y, cuts +Y by 2.2 mm into 5.0 mm wall -> 2.8 mm web!)
    front_pocket = SC.truss_pocket_cmds(
        _xz(70.5),
        "VarBL_FrontTruss",
        [[-57.5, 130.0], [-30.0, 132.0], [-30.0, 171.0]],
        2.2,
        target_body=BL,
        corner_r=3.5,
        floor_r=1.2,
        rim_chamfer=0.5,
        direction="negative",
    )
    for c in front_pocket:
        _addL(c)

    #     Rear C-Arch Recessed Truss Pockets (2 pockets on Y=124.5 face: upper servo web + lower C-arch diagonal!)
    #     Plane with x_dir=[-1,0,0], y_dir=[0,0,1] has normal = x_dir x y_dir = (0,+1,0) so direction='negative' cuts -Y!
    rear_plane = {"origin": [0.0, 124.5, 0.0], "x_dir": [-1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}
    rear_pocket_up = SC.truss_pocket_cmds(
        rear_plane,
        "VarBL_RearTrussUp",
        [[29.0, 130.0], [57.5, 130.0], [29.0, 173.0]],
        2.5,
        target_body=BL,
        corner_r=3.5,
        floor_r=1.2,
        rim_chamfer=0.5,
        direction="negative",
    )
    for c in rear_pocket_up:
        _addL(c)

    rear_pocket_lo = SC.truss_pocket_cmds(
        rear_plane,
        "VarBL_RearTrussLo",
        [[29.0, 82.0], [50.0, 114.0], [29.0, 114.0]],
        2.5,
        target_body=BL,
        corner_r=3.0,
        floor_r=1.2,
        rim_chamfer=0.5,
        direction="negative",
    )
    for c in rear_pocket_lo:
        _addL(c)

    # 1e. 5x DIRECT-TAP M3 HOLES (m3_tap_dia = 2.8 mm, 12.5 mm engagement — ZERO hex nuts!)
    #     (1) Upper Front: (Y=67.0, Z=179.0); (2-5) Rear spine: Y=129.5 at Z=178.0, 161.0, 137.0, 62.5
    m3_bolt_yz = [
        (67.0, 179.0),
        (129.5, 178.0),
        (129.5, 161.0),
        (129.5, 137.0),
        (129.5, 62.5),
    ]
    _addL(SC.cmd("sketch.create", plane=_yz(-1.0, 0.0, 0.0), name="VarBL_M3Taps_Sk"))
    for by, bz in m3_bolt_yz:
        cmds.append(SC.cmd("sketch.circle.center", center=[by, bz], diameter="m3_tap_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addL(SC.cmd("solid.extrude", distance="12.5 mm", direction="negative", operation="cut", targets=[BL], name="VarBL_M3Taps_Cut"))

    # 1f. SMOOTH FRIDGE-BRACKET FILLETS & CHAMFERS ON LEFT EXOSKELETON (fit='reduce' safe!)
    #     Rear & top internal roots R3.0 (clear of Servo by +3.25..4.25 mm); Front internal root R1.0 (75.0+1.0=76.0 < 76.25!)
    _addL(SC.cmd(
        "solid.fillet",
        body=BL,
        radius="3.0 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[
            [-61.5, 118.0, 145.0], # Servo plate inner rear vertical root
            [-45.0, 75.0, 175.0],  # Top roof inner front root (+4.25 mm above Servo top!)
            [-45.0, 118.0, 175.0], # Top roof inner rear root
            [-27.25, 100.0, 72.0], # Lower foot inner transition
        ],
        name="VarBL_InternalRoot_R3",
    ))
    _addL(SC.cmd(
        "solid.fillet",
        body=BL,
        radius="1.0 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[[-61.5, 75.0, 145.0]],  # Front inner root: 75.0 + 1.0 = 76.0 < 76.25 Servo front!
        name="VarBL_FrontInnerRoot_R1",
    ))
    _addL(SC.cmd(
        "solid.fillet",
        body=BL,
        radius="2.0 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[
            [-64.8, 70.5, 145.0],  # Outer front vertical edge
            [-64.8, 124.5, 145.0], # Outer rear vertical edge
            [-64.8, 95.0, 181.0],  # Outer top horizontal edge
            [-45.0, 70.5, 181.0],  # Top roof front edge
            [-45.0, 124.5, 181.0], # Top roof rear edge
            [-13.5, 134.5, 170.0], # Rear boss outer edge upper
            [-13.5, 134.5, 140.0], # Rear boss outer edge mid
            [-13.5, 134.5, 62.5],  # Rear boss outer edge lower
            [-27.25, 67.0, 62.5],  # Lower foot outer front vertical
            [-27.25, 124.5, 62.5], # Lower foot outer rear vertical
            [-24.0, 67.0, 72.0],   # Lower foot top front lip
            [-24.0, 67.0, 53.5],   # Lower foot bottom front lip
        ],
        name="VarBL_ExternalSoft_R2",
    ))

    cmds.append(SC.assign_appearance(bodies=[BL], color=SC.COLOR_SLATE_BLUE, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("1. Focus Exoskeleton Left", features=f_left))

    # ==========================================================================
    # PART 2: VarB_Focus_Exoskeleton_Right (Matching 360-deg Upper Spine + Full-Height Rear Strap + Cable Clip)
    # ==========================================================================
    BR = "VarB_Focus_Exoskeleton_Right"
    f_right: List[str] = []

    def _addR(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_right.append(nm)

    # 2a. Matching 360-deg Upper Spine Right Half (Z=[155.5, 185.0]) + Z-stop relief + Front M3 Clearance Ear
    _addR(SC.cmd("sketch.create", plane=_xy(155.5), name="VarBR_UpperCollar_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        ["1.0 mm", y_sp_fo],
        [x_sp_ro, y_sp_fo],
        [x_sp_ro, "124.5 mm"],
        ["12.5 mm", "124.5 mm"],
        ["12.5 mm", "134.5 mm"],
        ["1.0 mm", "134.5 mm"],
        ["1.0 mm", y_sp_r],
        [x_sp_r, y_sp_r],
        [x_sp_r, y_sp_f],
        ["1.0 mm", y_sp_f],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="29.5 mm", operation="new", body_name=BR, name="VarBR_UpperCollar_Ext"))

    _addR(SC.cmd("sketch.create", plane=_xy(155.5), name="VarBR_ZStopRelief_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["0.0 mm", "68.0 mm"], p1=["7.5 mm", "78.0 mm"]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="17.5 mm", operation="cut", targets=[BR], name="VarBR_ZStopRelief_Cut"))

    _addR(SC.cmd("sketch.create", plane=_xy(173.0), name="VarBR_FrontEar_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        ["1.0 mm", "62.5 mm"],
        ["12.5 mm", "62.5 mm"],
        ["12.5 mm", "71.5 mm"],
        ["1.0 mm", "71.5 mm"],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.end", radius="2.5 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="12.0 mm", operation="join", targets=[BR], name="VarBR_FrontEar_Ext"))

    # 2b. Right Lower Neck Cheek + Mid Rear Spine (Z=[124.0, 155.5]) + Top Shoulder Hook (Z=[155.5, 162.0])
    _addR(SC.cmd("sketch.create", plane=_xy(124.0), name="VarBR_MidStrap_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        ["1.0 mm", y_sp_r],
        [x_sp_r, y_sp_r],
        [x_sp_r, y_nk_r],
        [x_nk_r, y_nk_r],
        [x_nk_r, "80.0 mm"],
        [x_nk_ro, "80.0 mm"],
        [x_nk_ro, "124.5 mm"],
        ["12.5 mm", "124.5 mm"],
        ["12.5 mm", "134.5 mm"],
        ["1.0 mm", "134.5 mm"],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="31.5 mm", operation="join", targets=[BR], name="VarBR_MidStrap_Ext"))

    _addR(SC.cmd("sketch.create", plane=_xy(155.5), name="VarBR_ShoulderLip_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[x_sp_r, "80.0 mm"], p1=[x_nk_ro, "124.5 mm"]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="6.5 mm", operation="join", targets=[BR], name="VarBR_ShoulderLip_Ext"))

    # 2c. Full-Height Rear Spine Tie Column down to Lower Footing (Z=[53.5, 124.0], Y=[118.0, 124.5], X=[1.0, 26.75])
    #     + Lower Footing Right Cradle (Z=[53.5, 72.0], hugs right lower neck below Right Coarse Knob!)
    _addR(SC.cmd("sketch.create", plane=_xy(53.5), name="VarBR_RearColumn_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=["1.0 mm", "118.0 mm"], p1=[x_nk_ro, "124.5 mm"]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="70.5 mm", operation="join", targets=[BR], name="VarBR_RearColumn_Ext"))

    _addR(SC.cmd("sketch.create", plane=_xy(53.5), name="VarBR_LowerFoot_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        ["1.0 mm", y_sp_r],
        [x_sp_r, y_sp_r],
        [x_sp_r, y_nk_r],
        [x_nk_r, y_nk_r],
        [x_nk_r, "84.0 mm"],
        [x_nk_ro, "84.0 mm"],
        [x_nk_ro, "124.5 mm"],
        ["12.5 mm", "124.5 mm"],
        ["12.5 mm", "134.5 mm"],
        ["1.0 mm", "134.5 mm"],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="18.5 mm", operation="join", targets=[BR], name="VarBR_LowerFoot_Ext"))

    # 2d. Fridge_Bracket Recessed Truss Pocket on Right Rear Column (Y=124.5, X=[6.0, 22.0], Z=[78.0, 97.0])
    #     Plane normal = +Y (x_dir=[-1,0,0], y_dir=[0,0,1]) -> u = -X in [-22, -6]
    right_rear_pocket = SC.truss_pocket_cmds(
        {"origin": [0.0, 124.5, 0.0], "x_dir": [-1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]},
        "VarBR_RearTruss",
        [[-22.0, 77.0], [-6.0, 77.0], [-6.0, 97.0], [-22.0, 97.0]],
        2.5,
        target_body=BR,
        corner_r=3.0,
        floor_r=1.2,
        rim_chamfer=0.5,
        direction="negative",
    )
    for c in right_rear_pocket:
        _addR(c)

    # 2e. Smooth Integrated Snap-In Rear TTL Cable C-Clip (Z=[103.0, 117.0] — +20 mm clear of Z=137 & Z=62.5 M3 bolts!)
    _addR(SC.cmd("sketch.create", plane=_xy(103.0), name="VarBR_CableClip_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [15.0, 124.0],
        [24.5, 124.0],
        [24.5, 134.0],
        [17.5, 134.0],
        [17.5, 131.5],
        [21.5, 131.5],
        [21.5, 127.0],
        [17.5, 127.0],
        [17.5, 128.5],
        [15.0, 128.5],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="14.0 mm", operation="join", targets=[BR], name="VarBR_CableClip_Ext"))

    # 2f. 5x Counterbored M3 Clearance Bolt Holes (all driven straight -X from wide-open +X air!)
    _addR(SC.cmd("sketch.create", plane=_yz(1.0, 0.0, 0.0), name="VarBR_M3Clear_Sk"))
    for by, bz in m3_bolt_yz:
        cmds.append(SC.cmd("sketch.circle.center", center=[by, bz], diameter="m3_hole_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="14.0 mm", operation="cut", targets=[BR], name="VarBR_M3Clear_Cut"))

    # Counterbore recess Ø6.0 x 3.5 mm from outer +X boss face (X=12.5 -> X=9.0)
    _addR(SC.cmd("sketch.create", plane=_yz(12.5, 0.0, 0.0), name="VarBR_M3CBore_Sk"))
    for by, bz in m3_bolt_yz:
        cmds.append(SC.cmd("sketch.circle.center", center=[by, bz], diameter="6.0 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addR(SC.cmd("solid.extrude", distance="3.5 mm", direction="negative", operation="cut", targets=[BR], name="VarBR_M3CBore_Cut"))

    # 2g. Smooth Fillets on Right Exoskeleton Strap
    _addR(SC.cmd(
        "solid.fillet",
        body=BR,
        radius="2.0 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[
            [26.75, 80.0, 140.0],
            [26.75, 124.5, 140.0],
            [26.75, 84.0, 62.5],
            [26.75, 124.5, 62.5],
            [22.75, 71.0, 170.0],
            [22.75, 124.5, 170.0],
        ],
        name="VarBR_OuterSoft_R2",
    ))

    cmds.append(SC.assign_appearance(bodies=[BR], color=SC.COLOR_SLATE_BLUE, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("2. Focus Exoskeleton Right", features=f_right))

    # ==========================================================================
    # PART 3: VarB_Focus_FineKnob_Clamp_Gear (36T @ m=1.25 + Tapered Split Pinch Collar)
    # ==========================================================================
    BG = "VarB_Focus_FineKnob_Clamp_Gear"
    f_gear: List[str] = []

    def _addG(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer", "solid.pattern.circular"):
            nm = c["params"].get("name")
            if nm:
                f_gear.append(nm)

    # 3a. Unbroken parametric focus_knob_teeth (36T) ISO 53 gear at X=[-65.40 -> -73.40] (-X extrusion, rot=90 deg)
    g_cmds, g_fnames = _named_gear(
        "VarBF_KnobGear",
        module_expr="focus_gear_module",
        teeth_expr="focus_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[-65.40, AXIS_Y, AXIS_Z],
        axis="-X",
        rotation_deg_expr="90",
        operation="new",
        body_name=BG,
    )
    cmds.extend(g_cmds)
    f_gear.extend(g_fnames)

    # 3b. Solid 4.65 mm transition hub (X=[-65.40 -> -60.75], OD=29.0 mm) + 15.25 mm tapered collar shell (X=[-60.75 -> -45.50])
    _addG(SC.cmd("sketch.create", plane=_yz(-65.40, AXIS_Y, AXIS_Z), name="VarBF_Hub_Sk"))
    cmds.append(SC.dim_circle([0.0, 0.0], 29.0))
    cmds.append(SC.cmd("sketch.finish"))
    _addG(SC.cmd("solid.extrude", distance="4.65 mm", operation="join", targets=[BG], name="VarBF_Hub_Ext"))

    # Collar outer shell (X=[-60.75 -> -45.50], OD=31.0 -> 33.0 mm following 3.7-deg fine knob taper!)
    _addG(SC.cmd("sketch.create", plane=_yz(-60.75, AXIS_Y, AXIS_Z), name="VarBF_CollarOuter_Sk"))
    cmds.append(SC.dim_circle([0.0, 0.0], 30.8))
    cmds.append(SC.cmd("sketch.finish"))
    _addG(SC.cmd("solid.extrude", distance="15.25 mm", taper="3.7 deg", operation="join", targets=[BG], name="VarBF_CollarOuter_Ext"))

    # Compact Rounded M3 Direct-Tap Pinch Ear on BOTTOM (-Z, Y=90.5, Z=[75.8, 86.0], R_max = 22.2 mm!)
    #   Clears Servo Z_bot=124.25 by +4.25 mm AND C-Arch R_in=27.5 by +5.3 mm at ALL 360 deg rotation angles!
    #   Tap lug (+Y side, 10.5 mm engagement!), clearance lug (-Y side, 5.5 mm), split slot 1.8 mm!
    _addG(SC.cmd("sketch.create", plane=_yz(-59.50, AXIS_Y, AXIS_Z), name="VarBF_PinchEar_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [-6.5, -14.0],
        [-6.5, -21.8],
        [11.2, -21.8],
        [11.2, -13.5],
    ], closed=True))
    cmds.append(SC.cmd("sketch.fillet", point="l1.end", radius="2.5 mm"))
    cmds.append(SC.cmd("sketch.fillet", point="l2.end", radius="2.5 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addG(SC.cmd("solid.extrude", distance="13.5 mm", operation="join", targets=[BG], name="VarBF_PinchEar_Ext"))

    # Cut exact 3.7-deg tapered bore matching Fine_Focus_Knob + print_clearance (+0.25 mm radial)
    #   Fine knob radius at X=-45.50: 12.25 - 0.50*tan(3.7) = 12.218 -> bore D = 24.436 + 2*print_clearance
    _addG(SC.cmd("sketch.create", plane=_yz(-45.50, AXIS_Y, AXIS_Z, flip_x=True), name="VarBF_TaperBore_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="24.44 mm + 2 * print_clearance"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addG(SC.cmd("solid.extrude", distance="15.30 mm", taper="-3.7 deg", operation="cut", targets=[BG], name="VarBF_TaperBore_Cut"))

    # Cut 1.8 mm axial pinch split slot along bottom (-Z) through collar & pinch ear (NOT into unbroken gear!)
    _addG(SC.cmd("sketch.create", plane=_yz(-60.40, AXIS_Y, AXIS_Z), name="VarBF_SplitSlot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-0.9, -23.0], p1=[0.9, -11.0]))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addG(SC.cmd("solid.extrude", distance="15.0 mm", operation="cut", targets=[BG], name="VarBF_SplitSlot_Cut"))

    # Tangential M3 clamp bolt (axis along +Y at X=-52.75, Z=AXIS_Z - 18.2 = 79.8 mm):
    #   Clearance hole m3_hole_dia from -Y lug (Y=84.0 -> 90.5), direct-tap m3_tap_dia in +Y lug (Y=90.5 -> 101.7, 10.3 mm deep!)
    _addG(SC.cmd("sketch.create", plane=_xz(AXIS_Y - 7.0, -52.75, AXIS_Z - 18.2), name="VarBF_M3Clear_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="m3_hole_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addG(SC.cmd("solid.extrude", distance="7.5 mm", direction="negative", operation="cut", targets=[BG], name="VarBF_M3Clear_Cut"))

    _addG(SC.cmd("sketch.create", plane=_xz(AXIS_Y + 0.5, -52.75, AXIS_Z - 18.2), name="VarBF_M3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="m3_tap_dia"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addG(SC.cmd("solid.extrude", distance="11.5 mm", direction="negative", operation="cut", targets=[BG], name="VarBF_M3Tap_Cut"))

    # Smooth hub fillet & collar rim break
    _addG(SC.cmd(
        "solid.fillet",
        body=BG,
        radius="1.2 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[
            [-65.40, AXIS_Y, AXIS_Z + 14.5],
            [-45.50, AXIS_Y, AXIS_Z + 16.4],
        ],
        name="VarBF_HubFillets_R1_2",
    ))

    cmds.append(SC.assign_appearance(bodies=[BG], color=SC.COLOR_AMBER_ORANGE, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("3. Fine Focus Clamp Gear", features=f_gear))

    # ==========================================================================
    # PART 4: VarB_Focus_Motor_Pinion (Flat Direct-Mount 24T @ m=1.25 on HN11-N101 Horn)
    # ==========================================================================
    BP = "VarB_Focus_Motor_Pinion"
    f_pin: List[str] = []

    def _addP(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer", "solid.pattern.circular"):
            nm = c["params"].get("name")
            if nm:
                f_pin.append(nm)

    p_cmds, p_fnames = _named_gear(
        "VarBF_Pinion",
        module_expr="focus_gear_module",
        teeth_expr="focus_motor_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[-65.40, AXIS_Y, z_servo],
        axis="-X",
        rotation_deg_expr="270 + 180 / focus_motor_teeth",
        bore_dia_expr="8.5 mm",
        operation="new",
        body_name=BP,
    )
    cmds.extend(p_cmds)
    f_pin.extend(p_fnames)

    # 4x M2 horn mounting holes on Ø16.0 mm PCD (Ø2.3 through + Ø4.4 x 2.5 mm counterbore from outer -X face -73.40!)
    pcd_r = 8.0
    _addP(SC.cmd("sketch.create", plane=_yz(-65.40, AXIS_Y, z_servo, flip_x=True), name="VarBF_HornHoles_Sk"))
    for ang_deg in (45, 135, 225, 315):
        ar = math.radians(ang_deg)
        cmds.append(SC.cmd("sketch.circle.center", center=[round(pcd_r * math.cos(ar), 4), round(pcd_r * math.sin(ar), 4)], diameter="2.3 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addP(SC.cmd("solid.extrude", distance="9.0 mm", operation="cut", targets=[BP], name="VarBF_HornHoles_Cut"))

    _addP(SC.cmd("sketch.create", plane=_yz(-73.40, AXIS_Y, z_servo), name="VarBF_HornCBore_Sk"))
    for ang_deg in (45, 135, 225, 315):
        ar = math.radians(ang_deg)
        cmds.append(SC.cmd("sketch.circle.center", center=[round(pcd_r * math.cos(ar), 4), round(pcd_r * math.sin(ar), 4)], diameter="4.4 mm"))
    cmds.append(SC.cmd("sketch.finish_auto_constrain"))
    _addP(SC.cmd("solid.extrude", distance="2.5 mm", operation="cut", targets=[BP], name="VarBF_HornCBore_Cut"))

    cmds.append(SC.assign_appearance(bodies=[BP], color=SC.COLOR_TEAL_CYAN, pbr=_pbr_print()))
    cmds.append(SC.group_timeline("4. Focus Motor Pinion", features=f_pin))

    # ==========================================================================
    # FINAL FEATURE: Strip ALL Ref_* bodies via solid.remove (ZERO leaked refs!)
    # ==========================================================================
    ref_bodies_to_strip = [
        "Microscope_Frame",
        "Microscope_Frame (2)",
        "Microscope_ZCarrier_Optics",
        *[f"Microscope_ZCarrier_Optics ({i})" for i in range(2, 11)],
        "Coarse_Focus_Knobs",
        "Fine_Focus_Knobs",
        "XL430_W250_T",
    ]
    cmds.append(SC.remove_bodies(ref_bodies_to_strip))
    cmds.append(SC.group_timeline("0. Static References", features=ref_feats))
    cmds.append(SC.group_browser("Variant B Focus Printable Parts", items=[BL, BR, BG, BP], folder="bodies"))
    return cmds


def write_manifest() -> None:
    """Write Gate 1-5 verification & Phase 3 assembly manifest JSON."""
    printed = [
        "VarB_Focus_Exoskeleton_Left",
        "VarB_Focus_Exoskeleton_Right",
        "VarB_Focus_FineKnob_Clamp_Gear",
        "VarB_Focus_Motor_Pinion",
    ]
    servo_name = "XL430_W250_T"
    manifest: Dict[str, Any] = {
        "name": "Variant B — Ultra-Stiff Exoskeleton Truss (Focus)",
        "context_inserts": [
            {
                "path": "cad/parts/00_xl430_w250_t.sc",
                "name": "VarB_Servo_Focus",
                "matrix": _servo_matrix_numeric(37.5),
            }
        ],
        "mod_bodies": printed + [servo_name],
        "printed_bodies": printed,
        "slew": {
            "stage_x_bodies": ["Stage_X_Carriage"],
            "stage_x_travels": [0.0, 60.0],
            "stage_yz_bodies": [],
            "stage_yz_corners": [[-15.0, -7.0], [-15.0, 4.5], [15.0, -7.0], [15.0, 4.5]],
            "rotating_gears": [
                {
                    "name": "VarB_Focus_FineKnob_Clamp_Gear",
                    "body": "VarB_Focus_FineKnob_Clamp_Gear",
                    "origin": [-65.4, AXIS_Y, AXIS_Z],
                    "axis": [1.0, 0.0, 0.0],
                    "clamped_knob": "Fine_Focus_Knobs",
                    "coupled_pinion": {
                        "body": "VarB_Focus_Motor_Pinion",
                        "origin": [-65.4, AXIS_Y, SERVO_Z_DEFAULT],
                        "axis": [1.0, 0.0, 0.0],
                        "ratio": -36.0 / 24.0,
                    },
                }
            ],
        },
        "fasteners": [
            # 5x M3x16 direct-tap exoskeleton clamp bolts (all driven straight -X from wide-open +X air!)
            {"name": "M3_Focus_UpperFront", "origin_xyz": [12.5, 67.0, 179.0], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M3_Focus_UpperRearTop", "origin_xyz": [12.5, 129.5, 178.0], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M3_Focus_UpperRearMid", "origin_xyz": [12.5, 129.5, 161.0], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M3_Focus_LowerNeckRear", "origin_xyz": [12.5, 129.5, 137.0], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M3_Focus_LowerFootRear", "origin_xyz": [12.5, 129.5, 62.5], "axis_dir": [1, 0, 0], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
            # 4x M2.5x14 Focus XL430 mounting screws (bench stage before pinion, OR straight -X wide open!)
            {"name": "M2_5_FocusServo_1", "origin_xyz": [-64.8, 79.5, 127.5], "axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_Focus_Motor_Pinion", "VarB_Focus_FineKnob_Clamp_Gear"]},
            {"name": "M2_5_FocusServo_2", "origin_xyz": [-64.8, 101.5, 127.5], "axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_Focus_Motor_Pinion", "VarB_Focus_FineKnob_Clamp_Gear"]},
            {"name": "M2_5_FocusServo_3", "origin_xyz": [-64.8, 79.5, 167.5], "axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_Focus_Motor_Pinion", "VarB_Focus_FineKnob_Clamp_Gear"]},
            {"name": "M2_5_FocusServo_4", "origin_xyz": [-64.8, 101.5, 167.5], "axis_dir": [-1, 0, 0], "head_dia": 4.5, "shaft_len": 14, "driver_reach_mm": 40, "stage": "bench", "ignore_bodies": ["VarB_Focus_Motor_Pinion", "VarB_Focus_FineKnob_Clamp_Gear"]},
            # 4x M2x8 Focus Pinion horn screws (wide-open -X air!)
            {"name": "M2_FocusPinion_1", "origin_xyz": [-73.4, 96.16, 141.16], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 8, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M2_FocusPinion_2", "origin_xyz": [-73.4, 84.84, 141.16], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 8, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M2_FocusPinion_3", "origin_xyz": [-73.4, 84.84, 129.84], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 8, "driver_reach_mm": 40, "stage": "on_microscope"},
            {"name": "M2_FocusPinion_4", "origin_xyz": [-73.4, 96.16, 129.84], "axis_dir": [-1, 0, 0], "head_dia": 3.8, "shaft_len": 8, "driver_reach_mm": 40, "stage": "on_microscope"},
            # 1x M3x16 Fine Focus Clamp Gear pinch screw (driven +Y from wide-open front -Y air!)
            {"name": "M3_FocusGear_Pinch", "origin_xyz": [-52.75, 84.0, 79.8], "axis_dir": [0, -1, 0], "head_dia": 5.5, "shaft_len": 16, "driver_reach_mm": 40, "stage": "on_microscope"},
        ],
        "assembly_paths": [
            {"name": "Install_Focus_Exoskeleton_Left", "bodies": ["VarB_Focus_Exoskeleton_Left"], "vector": [-1, 0, 0], "distance_mm": 55.0, "steps": 6},
            {"name": "Install_Focus_Exoskeleton_Right", "bodies": ["VarB_Focus_Exoskeleton_Right"], "vector": [1, 0, 0], "distance_mm": 45.0, "steps": 5, "already_installed": ["VarB_Focus_Exoskeleton_Left"]},
            {"name": "Install_Focus_FineKnob_Gear", "bodies": ["VarB_Focus_FineKnob_Clamp_Gear"], "vector": [-1, 0, 0], "distance_mm": 45.0, "steps": 5, "already_installed": ["VarB_Focus_Exoskeleton_Left", "VarB_Focus_Exoskeleton_Right"]},
            {"name": "Install_Focus_Pinion", "bodies": ["VarB_Focus_Motor_Pinion"], "vector": [-1, 0, 0], "distance_mm": 35.0, "steps": 4, "already_installed": ["VarB_Focus_Exoskeleton_Left", "VarB_Focus_Exoskeleton_Right", "VarB_Focus_FineKnob_Clamp_Gear"]},
        ],
        "ratio_swaps": [
            {
                "name": "Focus 30T:30T (1:1, C=37.5 mm)",
                "params": {"focus_motor_teeth": "30", "focus_knob_teeth": "30"},
            },
        ],
        "joints_meta": {
            "focus_pinion_origin": [-65.4, AXIS_Y, SERVO_Z_DEFAULT],
            "focus_pinion_axis": [1.0, 0.0, 0.0],
            "focus_knob_origin": [-65.4, AXIS_Y, AXIS_Z],
            "focus_knob_axis": [1.0, 0.0, 0.0],
            "gear_ratio_expr": "-focus_motor_teeth / focus_knob_teeth",
            "servo_matrix": _servo_matrix_numeric(37.5),
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    META_OUT.write_text(json.dumps(manifest["joints_meta"], indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_OUT} & {META_OUT} OK!")


def main() -> None:
    print(f"\n=== Building Variant B Focus Mod: {OUT_SC} (bottom-up strict) ===")
    SC.run_script(build_var_b_focus_commands(), save_file=OUT_SC, param_check="strict")
    ev = SC.eval_design(OUT_SC)
    bodies = ev.get("bodies", [])
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    print(f"Saved {OUT_SC} OK! surviving_bodies={len(bodies)}, timeline_errors={len(tl_errs)}")
    expected = {
        "VarB_Focus_Exoskeleton_Left",
        "VarB_Focus_Exoskeleton_Right",
        "VarB_Focus_FineKnob_Clamp_Gear",
        "VarB_Focus_Motor_Pinion",
    }
    for b in bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:34s} closed={b['closed']} "
              f"X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
    actual = {b["name"] for b in bodies}
    assert actual == expected, f"Leaked/missing bodies! expected={expected}, actual={actual}"
    assert all(b["closed"] for b in bodies), "Open body detected!"
    assert not tl_errs, f"Timeline errors: {tl_errs}"
    write_manifest()


if __name__ == "__main__":
    main()
