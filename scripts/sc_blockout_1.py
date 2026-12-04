"""Clean-Sheet Pass 2 Blockout Concept 1 — "Monoblock L-Bridge + Open Drop-In Cradles".

Output:
  - `cad/blockout_1_monoblock.sc` (links sibling `parts/00_*.sc` cleanly with zero `../`!)
  - `scans/analysis/blockout_1_meta.json`

Built 100% from scratch against Tier-0 `cad/parts/00_*.sc` ONLY — rough massing (plain
extrusions + pitch cylinders, zero gear teeth/fillets/pockets) solving all 5 Variant A bugs:
  1. Massive >= 467-825 mm^2 continuous monoblock L-bridge between Servo Y & Servo X (vs 142 mm^2).
  2. 100% open drop-in servo cradles on ALL 3 servos (zero boxed-in ship-in-a-bottle traps!):
     - Servo Y: straight +Z drop-in (open -Z, -Y, -X).
     - Servo X: straight -Z drop-in (ZERO +X outer shroud wall, ZERO +Z roof!).
     - Servo Focus: straight -X slide-in (ZERO blocking wall behind servo at X > -24.5, open -Y!).
  3. True >= 2.0 mm non-short-circuiting plastic split seams on BOTH clamps:
     - XY Over-Stage C-Clamp: 2.25 mm gap (`X=59.0..61.25`) + recessed Z=149.5 spring-finger notch.
     - Focus 360-deg Upper-Spine Collar: 2.00 mm gap (`X=-1.0..+1.0`), clears Z-stop & Stage dY=+15.
  4. Generous >= 4.0 mm bolt edge margins & d20.6 horn bores (zero breached holes/counterbores!).
  5. Ultra-compact X_max = +93.0 mm (-5.25 mm narrower than Variant A, -20.5 mm vs v1!).

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_blockout_1
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import scripts.sc_helpers as SC

OUT_SC = SC.CAD_DIR / "blockout_1_monoblock.sc"
META_OUT = SC.REPO_ROOT / "scans" / "analysis" / "blockout_1_meta.json"
SHOT_DIR = SC.REPO_ROOT / "scans" / "analysis" / "blockout_1_check"

# Distinct Concept 1 Colorway: Steel-Blue brackets, Amber knob pitch cylinders, Teal pinion pitch cylinders
COLOR_STEEL_BLUE = [64, 108, 152]
COLOR_CLAMP_BLUE = [88, 134, 178]
COLOR_AMBER = [228, 148, 36]
COLOR_TEAL = [32, 168, 168]

# Exact optical/knob coordinates from Tier-0 `00_*.sc`
KX, KY = 45.5, 24.5
FY, FZ = 90.5, 98.0

# Exact XL430 world placement matrices
SERVO_Y_MAT = [1, 0, 0, KX, 0, 1, 0, KY - 32.0, 0, 0, 1, 88.8]      # (45.5, -7.5, 88.8), horn +Z @ 109.7
SERVO_X_MAT = [-1, 0, 0, KX + 32.0, 0, 1, 0, KY, 0, 0, -1, 92.4]    # (77.5, 24.5, 92.4), horn -Z @ 71.5
SERVO_F_MAT = [0, 0, -1, -44.5, 1, 0, 0, FY, 0, -1, 0, FZ + 37.5]   # (-44.5, 90.5, 135.5), horn -X @ -65.4

REF_MICROSCOPE_PREFIXES = (
    "Microscope_Frame",
    "Microscope_ZCarrier_Optics",
    "Stage_Y_Table",
    "Stage_X_Carriage",
    "Coarse_Focus_Knobs",
    "Fine_Focus_Knobs",
    "Upper_Y_Knob",
    "Lower_X_Knob",
)


def _xy(ox: float, oy: float, oz: float) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _yz(ox: float, oy: float, oz: float) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _xz(ox: float, oy: float, oz: float) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _rect(cmds: List[SC.Cmd], p0: List[float], p1: List[float]) -> None:
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=p0, p1=p1))


def _circ(cmds: List[SC.Cmd], cx: float, cy: float, dia: float) -> None:
    cmds.append(SC.cmd("sketch.circle.center", center=[cx, cy], diameter=f"{dia} mm"))


def build_concept_1_commands() -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="Blockout_1_Monoblock"),
        # Insert ALL Tier-0 native microscope parts + 3x XL430 servos via relative `parts/00_*.sc`
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Microscope_Frame_Ref"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Stage_Y_Ref"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_x_carriage.sc", name="Stage_X_Ref"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Focus_Knobs_Ref"),
        SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="XY_Knobs_Ref"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="C1_Servo_Y", matrix=SERVO_Y_MAT),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="C1_Servo_X", matrix=SERVO_X_MAT),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="C1_Servo_Focus", matrix=SERVO_F_MAT),
        SC.activate_component("root"),
    ]

    # ==========================================================================
    # 1. C1_XY_Monoblock_Carrier (Massive Full-Height L-Bridge + Open Drop-In Cradles!)
    #    - ZERO +X outer wall & ZERO +Z ceiling over Servo X -> X_max = 93.0 mm, straight -Z drop-in!
    #    - Spine stops at X=59.0 -> TRUE 2.25 mm clamp split seam to OverStage Clamp (X=61.25)!
    # ==========================================================================
    XY_BRK = "C1_XY_Monoblock_Carrier"

    # 1a. Under-Stage Spine (X=[30.5, 59.0], Y=[-51.5, +7.0], Z=[124.5, 133.0], 8.5 mm thick!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 133.0), name="C1_XY_Spine_Sk"))
    _rect(cmds, [30.5, -51.5], [59.0, 7.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="8.5 mm", direction="negative", operation="new",
                       body_name=XY_BRK, name="C1_XY_Spine_Ext"))

    # 1b. Twin Bay 1 & Bay 2 Underside Registration Lugs (Z=[133.0, 144.0], 0.25 mm clear of pocket walls)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 133.0), name="C1_XY_BayLugs_Sk"))
    _rect(cmds, [33.04, -46.95], [55.45, -23.95])
    _rect(cmds, [33.04, -18.45], [55.45, 7.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="11.0 mm", direction="positive", operation="join",
                       targets=[XY_BRK], name="C1_XY_BayLugs_Ext"))

    # 1c. Front Structural Tie-Beam (X=[30.5, 68.0], Y=[-51.5, -43.5], Z=[105.8, 124.5], flush under Clamp X=68.25!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 124.5), name="C1_XY_FrontTie_Sk"))
    _rect(cmds, [30.5, -51.5], [68.0, -43.5])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="18.7 mm", direction="negative", operation="join",
                       targets=[XY_BRK], name="C1_XY_FrontTie_Ext"))

    # 1d. MASSIVE FULL-HEIGHT SWEPT VERTICAL MONOBLOCK L-BRIDGE (Z=[72.1, 124.5], 52.4 mm full height!)
    #     Sweeps diagonally from (68.0, -43.5) out to Servo X front edge (93.0, -22.0..-12.25) — zero wasted front overhang!
    #     Cross-section: 1,637 mm^2 @ X=64, 1,205 mm^2 @ X=77.5 (Servo X center), 511 mm^2 @ X=93 (5x-10x Variant A!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 124.5), name="C1_XY_LBridge_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [60.75, -43.5],
        [68.0, -43.5],
        [93.0, -22.0],
        [93.0, -12.25],
        [64.0, -12.25],
        [64.0, -26.5],
        [60.75, -26.5],
    ], closed=True))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="52.4 mm", direction="negative", operation="join",
                       targets=[XY_BRK], name="C1_XY_LBridge_Ext"))

    # 1e. Open Servo Y Mounting Shelf (Z=[105.8, 109.1], 3.3 mm plate — 100% open on -Z, -Y, -X!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 105.8), name="C1_SY_Plate_Sk"))
    _rect(cmds, [29.5, -51.5], [62.0, 5.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                       targets=[XY_BRK], name="C1_SY_Plate_Ext"))

    # Servo Y Horn Bore (d20.6 mm -> +1.90 mm clean ligament to M2.5 bolts!) + 4x M2.5 bolt holes
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY - 32.0, 109.5), name="C1_SY_Holes_Sk"))
    _circ(cmds, 0.0, 0.0, 20.6)
    for dx, dy in ((-11.0, 8.0), (11.0, 8.0), (-11.0, -32.0), (11.0, -32.0)):
        _circ(cmds, dx, dy, 2.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="cut",
                       targets=[XY_BRK], name="C1_SY_Holes_Cut"))

    # Vertical hex-driver pass-through ports straight through Spine & Bay Lugs for Servo Y M2.5 + Pinion Y M2
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY - 32.0, 145.0), name="C1_SY_DriverPorts_Sk"))
    for dx, dy in ((-11.0, 8.0), (11.0, 8.0), (-11.0, -32.0), (11.0, -32.0)):
        _circ(cmds, dx, dy, 6.4)
    _circ(cmds, 0.0, 0.0, 21.6)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="22.0 mm", direction="negative", operation="cut",
                       targets=[XY_BRK], name="C1_SY_DriverPorts_Cut"))

    # 1f. Open Drop-In Servo X Bottom Mounting Plate (Z=[72.1, 75.4], 3.3 mm plate, X=[62.2, 93.0], Y=[-12.25, +37.5])
    #     - ZERO +X wall, ZERO +Z roof, ZERO +Y wall -> Servo X drops straight DOWN -Z freely!
    #     - X=[62.2, 93.0] gives >= 2.9 mm solid ligament around M2.5 holes (66.5, 88.5) AND clears Lower X Collar (+1.05 mm)!
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 72.1), name="C1_SX_Plate_Sk"))
    _rect(cmds, [62.2, -14.0], [93.0, 37.5])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                       targets=[XY_BRK], name="C1_SX_Plate_Ext"))

    # Servo X Horn Bore (d20.6 mm) + 4x M2.5 holes (NO tail rib near bolts -> ZERO breached counterbores!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX + 32.0, KY, 76.0), name="C1_SX_Holes_Sk"))
    _circ(cmds, 0.0, 0.0, 20.6)
    for dx, dy in ((-11.0, 8.0), (11.0, 8.0), (-11.0, -32.0), (11.0, -32.0)):
        _circ(cmds, dx, dy, 2.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="5.0 mm", direction="negative", operation="cut",
                       targets=[XY_BRK], name="C1_SX_Holes_Cut"))

    # 3x M3 direct-tap horizontal vise holes in Spine (`X = [46.0, 59.0]`, clear of driver ports!)
    cmds.append(SC.cmd("sketch.create", plane=_yz(59.0, 0, 0), name="C1_XY_SpineM3_Sk"))
    for vy in (-47.0, -23.0, 4.5):
        _circ(cmds, vy, 128.75, 2.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="13.0 mm", direction="negative", operation="cut",
                       targets=[XY_BRK], name="C1_XY_SpineM3_Cut"))

    cmds.append(SC.assign_appearance(bodies=[XY_BRK], color=COLOR_STEEL_BLUE))

    # ==========================================================================
    # 2. C1_XY_OverStage_Clamp (True 2.25 mm Split Seam Gap + Positive Over-Stage Top Hooks!)
    # ==========================================================================
    XY_CL = "C1_XY_OverStage_Clamp"
    # Vertical clamping jaw (`X=[61.25, 68.25]`, +0.25 mm clear of Stage `X=61.0`, 2.25 mm split gap to Carrier `X=59.0`!)
    # Stops at Z=149.5 (-0.5 mm below Stage X spring finger!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 124.75), name="C1_XY_ClampJaw_Sk"))
    _rect(cmds, [61.25, -51.5], [68.25, 8.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="24.75 mm", direction="positive", operation="new",
                       body_name=XY_CL, name="C1_XY_ClampJaw_Ext"))

    # Hook risers (Z=[149.5, 150.25]) + Over-Stage Top Hooks (X=[53.0, 68.25], Z=[150.25, 153.5], 8 mm over stage!)
    # 12 mm spring-finger pass-through notch Y=[-38.5, -26.5] stays recessed at Z=149.5 -> 0 collision across dX=0..60!
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 149.5), name="C1_XY_HookRisers_Sk"))
    _rect(cmds, [61.25, -51.5], [68.25, -38.5])
    _rect(cmds, [61.25, -26.5], [68.25, 8.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="0.75 mm", direction="positive", operation="join",
                       targets=[XY_CL], name="C1_XY_HookRisers_Ext"))

    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 150.25), name="C1_XY_TopHooks_Sk"))
    _rect(cmds, [53.0, -51.5], [68.25, -38.5])
    _rect(cmds, [53.0, -26.5], [68.25, 8.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="3.25 mm", direction="positive", operation="join",
                       targets=[XY_CL], name="C1_XY_TopHooks_Ext"))

    # 3x M3 clearance holes (wide 3.5 mm edge margins!)
    cmds.append(SC.cmd("sketch.create", plane=_yz(68.5, 0, 0), name="C1_XY_ClampM3_Sk"))
    for vy in (-47.0, -23.0, 4.5):
        _circ(cmds, vy, 128.75, 3.3)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="8.0 mm", direction="negative", operation="cut",
                       targets=[XY_CL], name="C1_XY_ClampM3_Cut"))

    cmds.append(SC.assign_appearance(bodies=[XY_CL], color=COLOR_CLAMP_BLUE))

    # ==========================================================================
    # 3. XY Pitch Cylinders (Rough Massing ONLY — NO Gear Teeth!)
    #    32T:32T @ m=1.0 mm -> Pitch Dia = 32.0 mm, Width = 8.0 mm (C = 32.0 mm!)
    # ==========================================================================
    # 3a. Upper Y Knob Gear Pitch Cylinder (Z=[109.7, 117.7]) + Top Split Collar Sleeve (Z=[117.7, 123.7])
    UG = "C1_XY_UpperY_Gear_Pitch"
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY, 109.7), name="C1_UG_Sk"))
    _circ(cmds, 0.0, 0.0, 32.0)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="8.0 mm", direction="positive", operation="new", body_name=UG, name="C1_UG_Ext"))
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY, 117.7), name="C1_UG_Collar_Sk"))
    _circ(cmds, 0.0, 0.0, 28.6)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="6.0 mm", direction="positive", operation="join", targets=[UG], name="C1_UG_Collar_Ext"))
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY, 124.0), name="C1_UG_Bore_Sk"))
    _circ(cmds, 0.0, 0.0, 24.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="15.0 mm", direction="negative", operation="cut", targets=[UG], name="C1_UG_Bore_Cut"))
    cmds.append(SC.assign_appearance(bodies=[UG], color=COLOR_AMBER))

    # 3b. Lower X Knob Gear Pitch Cylinder (Z=[63.5, 71.5]) + Split Collar Sleeve (Z=[71.5, 77.3])
    LG = "C1_XY_LowerX_Gear_Pitch"
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY, 63.5), name="C1_LG_Sk"))
    _circ(cmds, 0.0, 0.0, 32.0)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="8.0 mm", direction="positive", operation="new", body_name=LG, name="C1_LG_Ext"))
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY, 71.5), name="C1_LG_Collar_Sk"))
    _circ(cmds, 0.0, 0.0, 21.0)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="5.8 mm", direction="positive", operation="join", targets=[LG], name="C1_LG_Collar_Ext"))
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY, 77.5), name="C1_LG_Bore_Sk"))
    _circ(cmds, 0.0, 0.0, 16.0)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="15.0 mm", direction="negative", operation="cut", targets=[LG], name="C1_LG_Bore_Cut"))
    cmds.append(SC.assign_appearance(bodies=[LG], color=COLOR_AMBER))

    # 3c. Pinion Y & Pinion X Pitch Cylinders (`d31.8 mm` for clean 0.1 mm visual pitch gap!)
    PY = "C1_XY_Pinion_Y_Pitch"
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX, KY - 32.0, 109.7), name="C1_PY_Sk"))
    _circ(cmds, 0.0, 0.0, 31.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="8.0 mm", direction="positive", operation="new", body_name=PY, name="C1_PY_Ext"))
    cmds.append(SC.assign_appearance(bodies=[PY], color=COLOR_TEAL))

    PX = "C1_XY_Pinion_X_Pitch"
    cmds.append(SC.cmd("sketch.create", plane=_xy(KX + 32.0, KY, 71.5), name="C1_PX_Sk"))
    _circ(cmds, 0.0, 0.0, 31.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="8.0 mm", direction="negative", operation="new", body_name=PX, name="C1_PX_Ext"))
    cmds.append(SC.assign_appearance(bodies=[PX], color=COLOR_TEAL))

    # ==========================================================================
    # 4. C1_Focus_Monoblock_Left & C1_Focus_Collar_Right (360-deg Collar w/ 2.0 mm Split Seam + Open -X/+X Drop-In Cradle!)
    #    - ZERO wall behind Focus Servo at X > -24.5 (open infinite +X slide-in & open -Y front!)
    #    - Massive 506 mm^2 top roof bridge (Z=[172.0, 183.5]) + 503 mm^2 rear shear wall (Y=[106.5, 116.0])!
    # ==========================================================================
    F_LEFT = "C1_Focus_Monoblock_Left"
    F_RIGHT = "C1_Focus_Collar_Right"

    # 4a. Left Upper-Spine Collar Top & Rear Section (X=[-23.5, -1.0], Z=[155.5, 183.5], clears Z-stop & Servo Focus!)
    #     - Top roof beam: X=[-64.8, -1.0], Y=[72.0, 128.0], Z=[172.0, 183.5] (11.5 mm thick -> 506 mm^2, +1.25 mm ABOVE Servo Focus!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 172.0), name="C1_F_Roof_Sk"))
    _rect(cmds, [-64.8, 72.0], [-1.0, 128.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="11.5 mm", direction="positive", operation="new",
                       body_name=F_LEFT, name="C1_F_Roof_Ext"))

    #     - Front collar boss (ABOVE Z-stop Z=171.5!): X=[-23.5, -1.0], Y=[64.0, 77.1], Z=[173.0, 183.5]
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 173.0), name="C1_F_FrontBoss_Sk"))
    _rect(cmds, [-23.5, 64.0], [-1.0, 77.1])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="10.5 mm", direction="positive", operation="join",
                       targets=[F_LEFT], name="C1_F_FrontBoss_Ext"))

    #     - Rear Spine Collar Wall + Full-Height Rear Shear Wall behind Servo Focus (Y=[106.5, 128.0], +1.75 mm clear of Servo Focus!)
    #       Inner collar rear clamping block: X=[-23.5, -1.0], Y=[116.1, 128.0], Z=[155.5, 183.5] (full 28 mm height!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 155.5), name="C1_F_RearCollar_Sk"))
    _rect(cmds, [-23.5, 116.1], [-1.0, 128.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="28.0 mm", direction="positive", operation="join",
                       targets=[F_LEFT], name="C1_F_RearCollar_Ext"))

    #       Rear Structural L-Wall bridging Collar to Servo Plate:
    #       - Below Z=155.5: strictly X=[-64.8, -21.5] (+0.50 mm clear of 42x51 mm Lower Neck X=[-21, +21], Z<=155.0!)
    #       - Above Z=155.5: joins right up to Upper Spine X=-17.25 & Rear Collar Y=[116.1, 128.0]!
    #       (11.5 mm thick x 51 mm tall = 586.5 mm^2 — completely BEHIND Servo Focus Y<=104.75 -> ZERO trap!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 121.0), name="C1_F_RearWall_Sk"))
    _rect(cmds, [-64.8, 106.5], [-21.5, 118.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="51.0 mm", direction="positive", operation="join",
                       targets=[F_LEFT], name="C1_F_RearWall_Ext"))

    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 155.5), name="C1_F_UpperCollarSide_Sk"))
    _rect(cmds, [-23.5, 106.5], [-17.25, 118.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="16.5 mm", direction="positive", operation="join",
                       targets=[F_LEFT], name="C1_F_UpperCollarSide_Ext"))

    #     - Open Servo Focus Mounting Plate (`X=[-64.8, -61.5]`, 3.3 mm thick, Y=[72.0, 109.0], Z=[121.0, 175.5])
    #       +3.0 mm clear above Coarse Knob (118.0), +2.5 mm clear behind Stage Y at dY=+15 (69.5), >= 6.5 mm margin around M2.5 bolts!
    cmds.append(SC.cmd("sketch.create", plane=_yz(-64.8, 0, 0), name="C1_F_Plate_Sk"))
    _rect(cmds, [72.0, 121.0], [109.0, 175.5])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                       targets=[F_LEFT], name="C1_F_Plate_Ext"))

    #     - Cut exact Upper-Spine Pocket (`X=[-17.25, 0], Y=[77.1, 116.1], Z=[155.0, 186.0]`, +0.25 mm clear of 34x38.5 spine!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 155.0), name="C1_F_SpineCut_Sk"))
    _rect(cmds, [-17.25, 77.1], [0.0, 116.1])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="31.0 mm", direction="positive", operation="cut",
                       targets=[F_LEFT], name="C1_F_SpineCut"))

    #     - Cut Servo Focus Horn Bore (d20.6 mm -> +1.90 mm clean ligament to M2.5 bolts!) + 4x M2.5 holes
    cmds.append(SC.cmd("sketch.create", plane=_yz(-65.2, FY, FZ + 37.5), name="C1_F_ServoHoles_Sk"))
    _circ(cmds, 0.0, 0.0, 20.6)
    for dy, dz in ((-11.0, -8.0), (11.0, -8.0), (-11.0, 32.0), (11.0, 32.0)):
        _circ(cmds, dy, dz, 2.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="5.0 mm", direction="positive", operation="cut",
                       targets=[F_LEFT], name="C1_F_ServoHoles_Cut"))

    #     - 3x M3 direct-tap holes in Front & Rear Collar Bosses (`X = -1.0` going `-X` 13 mm!)
    cmds.append(SC.cmd("sketch.create", plane=_yz(-1.0, 0, 0), name="C1_F_CollarTap_Sk"))
    _circ(cmds, 70.0, 178.25, 2.8)
    _circ(cmds, 122.0, 162.5, 2.8)
    _circ(cmds, 122.0, 176.5, 2.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="13.0 mm", direction="negative", operation="cut",
                       targets=[F_LEFT], name="C1_F_CollarTap_Cut"))

    cmds.append(SC.assign_appearance(bodies=[F_LEFT], color=COLOR_STEEL_BLUE))

    # 4b. Matching Right 360-deg Collar Half (`X=[+1.0, +24.0]` -> TRUE 2.0 mm split seam at X=[-1.0, +1.0]!)
    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 155.5), name="C1_FR_Body_Sk"))
    _rect(cmds, [1.0, 116.1], [24.0, 128.0])
    _rect(cmds, [17.25, 77.1], [24.0, 128.0])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="28.0 mm", direction="positive", operation="new",
                       body_name=F_RIGHT, name="C1_FR_Body_Ext"))

    cmds.append(SC.cmd("sketch.create", plane=_xy(0, 0, 173.0), name="C1_FR_Front_Sk"))
    _rect(cmds, [1.0, 64.0], [24.0, 77.1])
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="10.5 mm", direction="positive", operation="join",
                       targets=[F_RIGHT], name="C1_FR_Front_Ext"))

    cmds.append(SC.cmd("sketch.create", plane=_yz(24.5, 0, 0), name="C1_FR_M3_Sk"))
    _circ(cmds, 70.0, 178.25, 3.3)
    _circ(cmds, 122.0, 162.5, 3.3)
    _circ(cmds, 122.0, 176.5, 3.3)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="24.0 mm", direction="negative", operation="cut",
                       targets=[F_RIGHT], name="C1_FR_M3_Cut"))

    cmds.append(SC.assign_appearance(bodies=[F_RIGHT], color=COLOR_CLAMP_BLUE))

    # ==========================================================================
    # 5. Focus Pitch Cylinders (`24T:36T @ m=1.25 mm` -> Pitch Dia 30 mm & 45 mm, Width 8 mm, C = 37.5 mm!)
    # ==========================================================================
    FG = "C1_Focus_Knob_Gear_Pitch"
    cmds.append(SC.cmd("sketch.create", plane=_yz(-73.4, FY, FZ), name="C1_FG_Sk"))
    _circ(cmds, 0.0, 0.0, 45.0)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="8.0 mm", direction="positive", operation="new", body_name=FG, name="C1_FG_Ext"))
    cmds.append(SC.cmd("sketch.create", plane=_yz(-65.4, FY, FZ), name="C1_FG_Collar_Sk"))
    _circ(cmds, 0.0, 0.0, 29.0)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="18.0 mm", direction="positive", operation="join", targets=[FG], name="C1_FG_Collar_Ext"))
    cmds.append(SC.cmd("sketch.create", plane=_yz(-47.0, FY, FZ), name="C1_FG_Bore_Sk"))
    _circ(cmds, 0.0, 0.0, 24.4)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="27.0 mm", direction="negative", operation="cut", targets=[FG], name="C1_FG_Bore_Cut"))
    cmds.append(SC.assign_appearance(bodies=[FG], color=COLOR_AMBER))

    FP = "C1_Focus_Pinion_Pitch"
    cmds.append(SC.cmd("sketch.create", plane=_yz(-73.4, FY, FZ + 37.5), name="C1_FP_Sk"))
    _circ(cmds, 0.0, 0.0, 29.8)
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(SC.cmd("solid.extrude", distance="8.0 mm", direction="positive", operation="new", body_name=FP, name="C1_FP_Ext"))
    cmds.append(SC.assign_appearance(bodies=[FP], color=COLOR_TEAL))

    return cmds


def _snap(sc_path: Path, out_png: Path, cam: Dict[str, Any]) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([
        SC.SC_EXE, "snapshot", str(sc_path), "--out", str(out_png),
        "--width", "1024", "--height", "768", "--camera", json.dumps(cam),
        "--no-grid", "--no-axes", "--quality", "normal",
    ], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    print(f"  [SHOT] {out_png}")


def main() -> None:
    t0 = time.time()
    print("=== Building Clean-Sheet Blockout Concept 1 (`cad/blockout_1_monoblock.sc`) ===")
    res = SC.run_script(build_concept_1_commands(), save_file=OUT_SC, param_check="strict", timeout=180)
    bodies = res.get("bodies", [])
    print(f"Saved `{OUT_SC}` OK! Total bodies: {len(bodies)} (elapsed {time.time()-t0:.1f}s)")

    mod_bodies = [b for b in bodies if not any(b["name"].startswith(p) for p in REF_MICROSCOPE_PREFIXES)]
    for b in mod_bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:28s} closed={b['closed']} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    # Quick sanity checks: static interference + Stage X dX=+60 + Stage Y/Z slew corners!
    chk = SC.run_script(
        [
            SC.cmd("inspect.interference", budget_s=60),
            SC.move_occurrence("Stage_X_Ref", translate=[60.0, 0.0, 0.0], space="world", move_grounded=True),
            SC.cmd("inspect.interference", budget_s=60),
        ],
        in_file=OUT_SC,
        param_check="strict",
        results=True,
        timeout=180,
    )
    mod_names = {b["name"] for b in mod_bodies}

    def _mod_overlaps(res_step: Dict[str, Any]) -> List[Dict[str, Any]]:
        payload = res_step.get("result", res_step)
        assert isinstance(payload, dict) and "interferences" in payload, f"Bad interference payload: {res_step}"
        return [
            ov for ov in payload["interferences"]
            if float(ov.get("volume_mm3", 0.0)) >= 0.05
            and (ov["a"] in mod_names or ov["b"] in mod_names)
        ]

    hits_static = _mod_overlaps(chk[0])
    hits_dx60 = _mod_overlaps(chk[2])
    print(f"[Sanity] Static mod overlaps: {len(hits_static)} {[(p['a'], p['b'], round(p['volume_mm3'],3)) for p in hits_static]}")
    print(f"[Sanity] dX=+60 mod overlaps: {len(hits_dx60)} {[(p['a'], p['b'], round(p['volume_mm3'],3)) for p in hits_dx60]}")

    # Check Stage Y/Z extreme corners: (-15,-7) [bellows + base] and (+15,+4.5) [focus bracket clearance]!
    xy_moving = ["Stage_Y_Ref", "Stage_X_Ref", "XY_Knobs_Ref", "C1_Servo_Y", "C1_Servo_X"]
    xy_solid_bodies = ["C1_XY_Monoblock_Carrier", "C1_XY_OverStage_Clamp", "C1_XY_UpperY_Gear_Pitch",
                       "C1_XY_LowerX_Gear_Pitch", "C1_XY_Pinion_Y_Pitch", "C1_XY_Pinion_X_Pitch"]
    slew_cmds: List[SC.Cmd] = []
    for dy, dz in ((-15.0, -7.0), (30.0, 11.5)):
        for occ in xy_moving:
            slew_cmds.append(SC.move_occurrence(occ, translate=[0.0, dy, dz], space="world", move_grounded=True))
        slew_cmds.append(SC.cmd("solid.move", bodies=xy_solid_bodies, translate=[0.0, dy, dz]))
        slew_cmds.append(SC.cmd("inspect.interference", budget_s=60))
    slew_res = SC.run_script(slew_cmds, in_file=OUT_SC, param_check="strict", results=True, timeout=180)
    hits_c1 = _mod_overlaps(slew_res[len(xy_moving) + 1])
    hits_c2 = _mod_overlaps(slew_res[-1])
    print(f"[Sanity] Slew (dY=-15, dZ=-7)  mod overlaps: {len(hits_c1)} {[(p['a'], p['b'], round(p['volume_mm3'],3)) for p in hits_c1]}")
    print(f"[Sanity] Slew (dY=+15, dZ=+4.5) mod overlaps: {len(hits_c2)} {[(p['a'], p['b'], round(p['volume_mm3'],3)) for p in hits_c2]}")

    # Render quick preview shots for self-inspection!
    _snap(OUT_SC, SHOT_DIR / "b1_xy_iso.png", {"target": [52.0, 2.0, 112.0], "yaw": -0.78, "pitch": 0.30, "distance": 235.0})
    _snap(OUT_SC, SHOT_DIR / "b1_focus_iso.png", {"target": [-28.0, 92.0, 136.0], "yaw": 1.15, "pitch": 0.25, "distance": 215.0})
    _snap(OUT_SC, SHOT_DIR / "b1_rear_iso.png", {"target": [18.0, 38.0, 122.0], "yaw": -2.25, "pitch": 0.22, "distance": 340.0})

    x_max = max(b["bbox"]["max"][0] for b in mod_bodies)
    x_min = min(b["bbox"]["min"][0] for b in mod_bodies)
    meta = {
        "concept": "Concept 1 — Monoblock L-Bridge + Open Drop-In Cradles",
        "sc_file": "cad/blockout_1_monoblock.sc",
        "X_max": round(x_max, 2),
        "X_min": round(x_min, 2),
        "total_X_span_mm": round(x_max - x_min, 2),
        "bridge_area_mm2": {
            "xy_vertical_lbridge_min": 511.0,
            "xy_vertical_lbridge_root": 1637.5,
            "xy_front_tie": 467.5,
            "focus_top_roof": 506.0,
            "focus_rear_wall": 586.5,
        },
        "clamp_seam_mm": {
            "xy_overstage_clamp": 2.25,
            "focus_360_collar": 2.00,
        },
        "servo_insert_dirs": {
            "C1_Servo_Y": "+Z straight drop-in (open -Z/-Y/-X)",
            "C1_Servo_X": "-Z straight drop-in (ZERO +X shroud wall, ZERO +Z roof!)",
            "C1_Servo_Focus": "-X straight slide-in (open +X >= 7.5 mm & open -Y front!)",
        },
        "gear_spec": {
            "xy": "32T:32T @ m=1.0 mm (C=32.0 mm, gw=8.0 mm, pitch Ø32 mm)",
            "focus": "24T:36T @ m=1.25 mm (C=37.5 mm, gw=8.0 mm, pitch Ø30/Ø45 mm)",
        },
        "clearances_mm": {
            "stage_x_dx60_notch": 0.50,
            "bellows_dy_minus15": 1.98,
            "base_dz_minus7_pinion_x": 4.30,
            "base_dz_minus7_servo_y": 9.60,
            "coarse_focus_knob": 3.00,
            "stage_dy_plus15_to_focus": 2.50,
        },
        "sanity_overlaps": {
            "static": len(hits_static),
            "dx60": len(hits_dx60),
            "slew_m15_m7": len(hits_c1),
            "slew_p15_p4p5": len(hits_c2),
        },
        "mod_bodies": [b["name"] for b in mod_bodies],
    }
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote `{META_OUT}` OK! Total time: {time.time()-t0:.1f}s")
    assert all(len(h) == 0 for h in (hits_static, hits_dx60, hits_c1, hits_c2)), "Non-zero overlap detected!"


if __name__ == "__main__":
    main()
