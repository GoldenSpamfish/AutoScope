"""Phase 1 (Consolidated): Build 8-body cad/microscope_base.sc + 1-body XL430_combined.step, and open LIVE on port 27878.

Consolidated kinematic reference bodies in cad/microscope_base.sc (8 bodies total, down from 52):
  1. Microscope_Frame           (base + sub-base + 4 feet + bellows + controls + head + camera + turret + eyepieces)
  2. Microscope_ZCarrier_Optics (Z-carrier column + binocular pods/bridge + 4 combined objectives)
  3. Stage_Y_Table              (stage plate + Abbe condenser + lens + XY bearing bushing)
  4. Stage_X_Carriage           (sliding X-rail + toothed X-rack)
  5. Upper_Y_Knob               (1 solid body)
  6. Lower_X_Knob               (1 solid body)
  7. Coarse_Focus_Knobs         (1 solid body)
  8. Fine_Focus_Knobs           (1 solid body)

Timeline grouped cleanly under `Reference Microscope` folder.
Single-body servo reference: `c:\\Code\\Microscope\\refs\\xl430\\XL430_combined.step` (`XL430_W250_T`).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import scripts.sc_helpers as SC

FRAME_PRIMARY_TARGET = "White Main Cast Frame"
FRAME_PRIMARY_TOOLS = [
    "Black Sub-Base Plate",
    "Rubber Foot FL",
    "Rubber Foot FR",
    "Rubber Foot RL",
    "Rubber Foot RR",
    "Illuminator Bellows",
    "Collector Lens (Frosted)",
    "Power Rocker Switch",
    "Dimmer Knob Body",
    "Dimmer Red Cap",
    "Rear DC Power Jack",
    "Z-Stop Thumbscrew",
    "Right Chrome Tension Screw",
    "Head Swivel Collar",
    "White Trinocular Head",
    "Black 4-Stage Camera Tube",
    "Turret Upper Black Ring",
    "Turret Silver Disk",
    "Binocular Eyepiece Left",
    "Binocular Eyepiece Right",
    "Binocular IPD Dial",
    "Binocular Central Bridge",
]

OBJ_GROUPS = [
    ("Obj 4x Black Barrel", ["Obj 4x Silver Collar", "Obj 4x Red Band", "Obj 4x Silver Nose Cone"]),
    ("Obj 10x Black Barrel", ["Obj 10x Silver Collar", "Obj 10x Yellow Band", "Obj 10x Silver Nose Cone"]),
    ("Obj 40x Black Barrel", ["Obj 40x Silver Collar", "Obj 40x Blue Band", "Obj 40x Silver Nose Cone"]),
    ("Obj 100x Black Barrel", ["Obj 100x Silver Collar", "Obj 100x White Band", "Obj 100x Silver Nose Cone"]),
]

FRAME_AUX_TARGET = "Black Z-Carrier Column"
FRAME_AUX_TOOLS = [
    "Obj 4x Black Barrel",
    "Obj 10x Black Barrel",
    "Obj 40x Black Barrel",
    "Obj 100x Black Barrel",
    "Binocular Prism Pod Left",
    "Binocular Prism Pod Right",
]

STAGE_Y_TARGET = "XY Mechanical Stage + Underside (Cast Black)"
STAGE_Y_TOOLS = [
    "Abbe Condenser + Iris Lever",
    "Condenser Top Lens",
    "XY Knob Bearing Bushing + Pinion",
]

STAGE_X_TARGET = "Black X-Axis Sliding Rail"
STAGE_X_TOOLS = [
    "Silver Toothed X-Rack",
]


def build_base_commands() -> List[SC.Cmd]:
    """Return SolidCraft commands for the consolidated 8-body base microscope + 14 disciplined parameters."""
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="Microscope_Base"),
        # Disciplined shared & gear-variant parameters ONLY
        SC.add_param("xy_gear_module", "1 mm", comment="XY stage spur gear module"),
        SC.add_param("xy_motor_teeth", "32", unit="", comment="XY motor pinion teeth (1:1 direct mesh default)"),
        SC.add_param("xy_knob_teeth", "32", unit="", comment="XY knob gear teeth (1:1 direct mesh default)"),
        SC.add_param("xy_center_dist", "(xy_motor_teeth + xy_knob_teeth) * xy_gear_module / 2", comment="XY direct-mesh center distance (32 mm default)"),
        SC.add_param("focus_gear_module", "1.25 mm", comment="Left fine focus spur gear module"),
        SC.add_param("focus_motor_teeth", "24", unit="", comment="Focus motor pinion teeth (1.5:1 default)"),
        SC.add_param("focus_knob_teeth", "36", unit="", comment="Focus knob gear teeth (1.5:1 default)"),
        SC.add_param("focus_center_dist", "(focus_motor_teeth + focus_knob_teeth) * focus_gear_module / 2", comment="Focus center distance (37.5 mm default)"),
        SC.add_param("gear_face_width", "8 mm", comment="3D-printed spur gear face width"),
        SC.add_param("gear_pressure_angle", "20 deg", unit="deg", comment="ISO 53 pressure angle"),
        SC.add_param("gear_backlash", "0.18 mm", comment="0.4 mm FDM tooth thinning backlash"),
        SC.add_param("print_clearance", "0.25 mm", comment="0.4 mm FDM clamp/fit clearance"),
        SC.add_param("m3_hole_dia", "3.3 mm", comment="M3 clearance bolt hole diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="Direct thread-into-plastic M3 tap hole diameter (>= 9 mm engagement)"),

        # 1. Microscope_Frame (42 bodies -> 2 clean stationary bodies!)
        SC.insert_step(
            SC.STEP_DIR / "frame_neck_v2.step",
            name="Microscope_Frame",
            flatten=True,
            link=False,
            up="y",
            matrix=SC.translation_matrix(0, 0, 0),
        ),
        SC.activate_component("Microscope_Frame"),
        SC.cmd("solid.combine", target=FRAME_PRIMARY_TARGET, tools=FRAME_PRIMARY_TOOLS, operation="join", touching="one_body"),
        SC.cmd("body.rename", body=FRAME_PRIMARY_TARGET, name="Microscope_Frame"),
    ]
    for obj_target, obj_tools in OBJ_GROUPS:
        cmds.append(SC.cmd("solid.combine", target=obj_target, tools=obj_tools, operation="join", touching="one_body"))
    cmds.extend([
        SC.cmd("solid.combine", target=FRAME_AUX_TARGET, tools=FRAME_AUX_TOOLS, operation="join", touching="one_body"),
        SC.cmd("body.rename", body=FRAME_AUX_TARGET, name="Microscope_ZCarrier_Optics"),
        SC.assign_appearance(bodies=["Microscope_Frame"], color=SC.COLOR_ENAMEL_WHITE),
        SC.assign_appearance(bodies=["Microscope_ZCarrier_Optics"], color=SC.COLOR_MATTE_BLACK),
        SC.activate_component("root"),

        # 2. Microscope_Stage (8 bodies -> 4 kinematically distinct bodies!)
        SC.insert_step(
            SC.STEP_DIR / "stage_underside_v2.step",
            name="Microscope_Stage",
            flatten=True,
            link=False,
            up="y",
            matrix=SC.translation_matrix(0, 0, 150.0),
        ),
        SC.activate_component("Microscope_Stage"),
        SC.cmd("solid.combine", target=STAGE_Y_TARGET, tools=STAGE_Y_TOOLS, operation="join", touching="one_body"),
        SC.cmd("body.rename", body=STAGE_Y_TARGET, name="Stage_Y_Table"),
        SC.cmd("solid.combine", target=STAGE_X_TARGET, tools=STAGE_X_TOOLS, operation="join", touching="one_body"),
        SC.cmd("body.rename", body=STAGE_X_TARGET, name="Stage_X_Carriage"),
        SC.cmd("body.rename", body="XY Upper Y-Knob (14-Flute)", name="Upper_Y_Knob"),
        SC.cmd("body.rename", body="XY Lower X-Knob (14-Flute)", name="Lower_X_Knob"),
        SC.assign_appearance(bodies=["Stage_Y_Table", "Upper_Y_Knob", "Lower_X_Knob"], color=SC.COLOR_MATTE_BLACK),
        SC.assign_appearance(bodies=["Stage_X_Carriage"], color=SC.COLOR_DARK_CHARCOAL),
        SC.activate_component("root"),

        # 3. Microscope_FocusKnobs (2 independent coaxial bodies!)
        SC.insert_step(
            SC.STEP_DIR / "focus_knobs_v2.step",
            name="Microscope_FocusKnobs",
            flatten=True,
            link=False,
            up="y",
            matrix=SC.translation_matrix(0, 90.5, 98.0),
        ),
        SC.activate_component("Microscope_FocusKnobs"),
        SC.cmd("body.rename", body="Coarse Focus Knobs (L+R)", name="Coarse_Focus_Knobs"),
        SC.cmd("body.rename", body="Fine Focus Knobs (L+R)", name="Fine_Focus_Knobs"),
        SC.assign_appearance(bodies=["Coarse_Focus_Knobs", "Fine_Focus_Knobs"], color=SC.COLOR_MATTE_BLACK),
        SC.activate_component("root"),

        # Group all reference import/combine features into one clean timeline folder
        SC.group_timeline(
            "Reference Microscope",
            features=[
                "Microscope_Frame", "Combine1", "Combine2", "Combine3", "Combine4", "Combine5", "Combine6",
                "Microscope_Stage", "Combine7", "Combine8",
                "Microscope_FocusKnobs",
            ],
        ),
    ])
    return cmds


def main() -> None:
    print("\n--- Building Consolidated 8-Body cad/microscope_base.sc (headless strict) ---")
    res = SC.run_script(build_base_commands(), save_file=SC.BASE_SC, param_check="strict")
    bodies = res.get("bodies", [])
    print(f"Saved {SC.BASE_SC} OK! Total bodies: {len(bodies)}")

    manifest: Dict[str, Any] = {
        "file": str(SC.BASE_SC),
        "total_bodies": len(bodies),
        "xl430_combined_step": str(SC.XL430_COMBINED_STEP),
        "xl430_ref_sc": str(SC.XL430_REF_SC),
        "bodies": [],
    }
    for b in bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:28s} closed={b['closed']} "
              f"X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
        manifest["bodies"].append({
            "name": b["name"],
            "closed": b["closed"],
            "bbox_min": [round(v, 3) for v in mn],
            "bbox_max": [round(v, 3) for v in mx],
        })

    manifest_path = SC.REPO_ROOT / "scans" / "analysis" / "sc_base_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path} OK!")

    print("\n--- Refreshing Consolidated Microscope_Base LIVE on SolidCraft port 27878 ---")
    SC.exec_live("doc.open", {"path": str(SC.BASE_SC)})
    SC.exec_live("view.isometric", {})
    SC.exec_live("view.fit", {})
    print("LIVE window refreshed & framed OK!")


if __name__ == "__main__":
    main()
