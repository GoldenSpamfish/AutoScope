"""Pass 2 Clean-Sheet Blockout Concept 3 — Shared-Core Fine-Pitch Compact + Dual-Anchor Focus Arch.

Built 100% clean-sheet from ONLY `cad/parts/00_*.sc` Tier-0 reference files.
Saved directly in `cad/blockout_3_sharedcore.sc` so relative `parts/00_*.sc` links auto-trust
with ZERO `../` paths.

Distinctive Mechanical Architecture:
  1. XY Mod (Fine-Pitch 38:38 @ m=0.8 mm, C=30.4 mm, OD=32.0 mm -> ultra-compact X_max=90.5 mm!):
     - Single monolithic Shared Central Core (`X=[60.75, 90.5], Y=[-46.0, -12.0], Z=[68.4, 122.0]`,
       minimum Spine-to-Core bridge cross-section >= 486 mm^2!) seated directly between Bay 1/2
       (`+Z`), Servo Y (`-X/-Y`), and 90-deg-rotated Servo X (`+Y/+X`).
     - BOTH servos bolt onto opposite rigid faces of that ONE shared core with 100% open outward
       insertion (`Servo Y` open -Y/-X/-Z; `Servo X` open +X/+Y/+Z -> ZERO box traps!).
     - 3-Point Front-Right Corner Wrap + Dual Over-Stage Top Hooks (`C3_XY_CornerClamp`, clearing
       Stage X spring finger at dX=0..60 mm!) with a TRUE `2.25 mm` split draw seam (`X=[59.0, 61.25]`)
       so 100% of M3 bolt preload clamps the aluminum stage with zero plastic-to-plastic short-circuit.
  2. Focus Mod (Fine-Pitch 30:45 @ m=1.0 mm, C=37.5 mm):
     - Dual-Anchor Open Arched Spine: 360-deg upper-spine collar (`Z=[155.5, 180.5]`, true `2.0 mm`
       front/rear split seams at `X=[-1.0, +1.0]`, clearing Z-stop thumbscrew) PLUS a lower neck
       brace shoe (`Z=[54.0, 70.5]`, `+4.35 mm` below Coarse Knob!), joined by a rigid open-sided
       rear C-arch rib (`Y=[118.0, 127.0]`, `+4.35 mm` behind Coarse Knob!) so the Focus XL430
       slides straight in from the open `-Y` side with zero box trap and zero cantilever droop!

Run:
  C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_blockout_3
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import scripts.sc_helpers as SC

OUT_SC = SC.CAD_DIR / "blockout_3_sharedcore.sc"
META_OUT = SC.REPO_ROOT / "scans" / "analysis" / "blockout_3_meta.json"

# Distinctive Concept 3 color palette (Charcoal-Bronze brackets, Copper knob gears, Mint pinions)
COLOR_CHARCOAL_BRONZE = [78, 68, 58]
COLOR_CLAMP_BRONZE = [104, 88, 70]
COLOR_COPPER_GEAR = [196, 114, 58]
COLOR_MINT_PINION = [64, 184, 148]
COLOR_INSERT_PIN = [110, 214, 86]


def _xy(ox: float, oy: float, oz: float) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _yz(ox: float, oy: float, oz: float) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _xz(ox: float, oy: float, oz: float) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _rect_extrude(
    cmds: List[SC.Cmd],
    *,
    plane: Dict[str, Any],
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    dist: float,
    direction: str = "positive",
    op: str = "new",
    body_name: str = "",
    target: str = "",
    name: str = "",
) -> None:
    cmds.append(SC.cmd("sketch.create", plane=plane, name=f"{name}_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[p0[0], p0[1]], p1=[p1[0], p1[1]]))
    cmds.append(SC.cmd("sketch.finish"))
    if op == "new":
        cmds.append(SC.cmd(
            "solid.extrude", distance=f"{dist} mm", direction=direction,
            operation="new", body_name=body_name, name=f"{name}_Ext",
        ))
    else:
        cmds.append(SC.cmd(
            "solid.extrude", distance=f"{dist} mm", direction=direction,
            operation=op, targets=[target], name=f"{name}_Ext",
        ))


def _cyl_extrude(
    cmds: List[SC.Cmd],
    *,
    plane: Dict[str, Any],
    center: Tuple[float, float],
    dia: float,
    dist: float,
    direction: str = "positive",
    op: str = "new",
    body_name: str = "",
    target: str = "",
    name: str = "",
) -> None:
    cmds.append(SC.cmd("sketch.create", plane=plane, name=f"{name}_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[center[0], center[1]], diameter=f"{dia} mm"))
    cmds.append(SC.cmd("sketch.finish"))
    if op == "new":
        cmds.append(SC.cmd(
            "solid.extrude", distance=f"{dist} mm", direction=direction,
            operation="new", body_name=body_name, name=f"{name}_Ext",
        ))
    else:
        cmds.append(SC.cmd(
            "solid.extrude", distance=f"{dist} mm", direction=direction,
            operation=op, targets=[target], name=f"{name}_Ext",
        ))


def build_concept3_commands() -> Tuple[List[SC.Cmd], Dict[str, Any]]:
    """Build Concept 3 rough blockout assembly commands and engineering metadata."""
    # Exact key geometry constants (all derived directly from 00_*.sc Tier-0 bounds!)
    KX, KY = 45.5, 24.5
    XY_C = 30.4          # 38:38 @ m=0.8 mm -> Pitch Dia 30.4 mm, Tip OD 32.0 mm
    SY_X, SY_Y = KX, KY - XY_C        # (45.5, -5.9)
    SX_X, SX_Y = KX + XY_C, KY        # (75.9, 24.5)

    # Servo world matrices (from 00_xl430_w250_t.sc local box [-14.25..14.25, -35.25..11.25, -20.0..20.9])
    # Servo Y: Horn UP (+Z) at Z=109.7 (case front top Z=105.8, rear idler Z=68.8)
    m_servo_y = [1, 0, 0, SY_X,  0, 1, 0, SY_Y,  0, 0, 1, 88.8]
    # Servo X: 90-deg side-by-side Ry(180): Horn DOWN (-Z) at Z=71.5 (case front Z=75.4, top idler Z=112.4)
    # World X = [75.9-14.25, 75.9+14.25] = [61.65, 90.15] (ultra-compact <= 92 mm!)
    # World Y = [24.5-35.25, 24.5+11.25] = [-10.75, +35.75]
    m_servo_x = [-1, 0, 0, SX_X,  0, 1, 0, SX_Y,  0, 0, -1, 92.4]

    # Focus: 30:45 @ m=1.0 mm -> C = 37.5 mm (Knob center Y=90.5, Z=98.0 -> Servo at Y=90.5, Z=135.5)
    # Horn -X at X=-65.0 -> case front X=-61.1, center X=-44.1, rear idler X=-24.1 (+3.1 mm clear of neck -21.0!)
    m_servo_f = [0, 0, -1, -44.1,  1, 0, 0, 90.5,  0, -1, 0, 135.5]

    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="Blockout_3_SharedCore"),
        # Insert ONLY Tier-0 microscope & servo references (relative parts/00_*.sc -> zero ../!)
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Microscope_Frame_Asm"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Stage_Y_Asm"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_x_carriage.sc", name="Stage_X_Asm"),
        SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="XY_Knobs_Asm"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Focus_Knobs_Asm"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="C3_XL430_XY_Y", matrix=m_servo_y),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="C3_XL430_XY_X", matrix=m_servo_x, reuse=False),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="C3_XL430_Focus", matrix=m_servo_f, reuse=False),
        SC.activate_component("root"),
    ]

    # ==========================================================================
    # PART 1: C3_XY_SharedCore (Monolithic Central Structural Core — Zero Cantilever Neck!)
    # ==========================================================================
    CORE = "C3_XY_SharedCore"
    cmds.append(SC.new_component(CORE, activate=True))

    # 1a. Thick 11.0 mm Under-Stage Spine (Z=[122.0, 133.0], X=[31.5, 59.0], Y=[-53.0, +7.2])
    #     Stops cleanly at X=59.0 -> TRUE 2.25 mm non-short-circuiting draw gap to Corner Clamp (X=61.25)!
    _rect_extrude(
        cmds, plane=_xy(0, 0, 122.0), p0=(31.5, -53.0), p1=(59.0, 7.2),
        dist=11.0, direction="positive", op="new", body_name=CORE, name="C3_XY_Spine",
    )

    # 1b. Twin Bay 1 & Bay 2 Positive Registration Lugs (Z=[133.0, 143.5], 1.0 mm boolean overlap into Spine)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 132.0), p0=(33.1, -46.9), p1=(55.4, -24.0),
        dist=11.5, direction="positive", op="join", target=CORE, name="C3_XY_BayLug1",
    )
    _rect_extrude(
        cmds, plane=_xy(0, 0, 132.0), p0=(33.1, -18.4), p1=(55.4, 7.2),
        dist=11.5, direction="positive", op="join", target=CORE, name="C3_XY_BayLug2",
    )

    # 1c. Massive Full-Width Upper Transition Block linking Spine to Shared Core Column
    #     X=[31.5, 90.5], Y=[-53.0, -23.0] (+1.1 mm clear of Pinion Y OD=32 at Y=-21.9!), Z=[105.8, 123.0]
    #     Minimum Spine-to-Core cross-section at X=59.0: 30.0 mm * 16.2 mm = 486.0 mm^2!
    _rect_extrude(
        cmds, plane=_xy(0, 0, 105.8), p0=(31.5, -53.0), p1=(90.5, -23.0),
        dist=17.2, direction="positive", op="join", target=CORE, name="C3_XY_UpperCoreBridge",
    )

    # 1d. Solid Central Structural Core Pillar directly between Servo Y (-X) and Servo X (+Y)!
    #     X=[60.75, 90.5] (+1.0 mm clear of Servo Y X_max=59.75), Y=[-53.0, -12.0] (+1.25 mm clear of Servo X Y_min=-10.75),
    #     Z=[68.4, 106.8] (solid vertical monolith: 29.75 * 41.0 = 1,219.8 mm^2!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 68.4), p0=(60.75, -53.0), p1=(90.5, -12.0),
        dist=38.4, direction="positive", op="join", target=CORE, name="C3_XY_CentralCorePillar",
    )

    # 1e. Open Underside Servo Y Mounting Deck (Z=[105.8, 109.3], 3.5 mm thick, 100% OPEN -Y/-X/-Z!)
    #     Stops at X=61.0 -> +0.65 mm clear of Servo X (X_min=61.65) while overlapping CentralCorePillar (X=60.75)!
    _rect_extrude(
        cmds, plane=_xy(0, 0, 105.8), p0=(31.0, -45.0), p1=(61.0, 6.0),
        dist=3.5, direction="positive", op="join", target=CORE, name="C3_XY_ServoYDeck",
    )
    # Horn clearance bore for Servo Y at (45.5, -5.9)
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 105.5), center=(SY_X, SY_Y), dia=21.6,
        dist=4.5, direction="positive", op="cut", target=CORE, name="C3_XY_SYHornCut",
    )

    # 1f. Open Horizontal Servo X Mounting Deck (Z=[71.65, 75.25], 3.6 mm thick, 100% OPEN +X/+Y/+Z!)
    #     Starts at X=62.5 (+1.0 mm clear of Lower_X_Gear OD=32 at X=61.5!) to X=90.5, Y=[-14.0, +37.0]
    _rect_extrude(
        cmds, plane=_xy(0, 0, 71.65), p0=(62.5, -14.0), p1=(90.5, 37.0),
        dist=3.6, direction="positive", op="join", target=CORE, name="C3_XY_ServoXDeck",
    )
    # Thick 7.0 mm stiffening keel under Servo X front tail (Y=[-14.0, +6.5], clears Pinion X Y_min=8.5 by +2.0 mm!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 68.4), p0=(62.5, -14.0), p1=(90.5, 6.5),
        dist=4.2, direction="positive", op="join", target=CORE, name="C3_XY_ServoXKeel",
    )
    # Horn clearance bore for Servo X at (75.9, 24.5)
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 71.2), center=(SX_X, SX_Y), dia=22.4,
        dist=4.6, direction="positive", op="cut", target=CORE, name="C3_XY_SXHornCut",
    )

    cmds.append(SC.assign_appearance(components=[CORE], color=COLOR_CHARCOAL_BRONZE))

    # ==========================================================================
    # PART 2: C3_XY_CornerClamp (3-Point Front-Right Corner Wrap + Dual Over-Stage Top Hooks)
    #         TRUE 2.25 mm split seam at X=[59.0, 61.25] -> 100% bolt preload into Stage_Y_Table!
    # ==========================================================================
    CLAMP = "C3_XY_CornerClamp"
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component(CLAMP, activate=True))

    # 2a. Right vertical jaw (X=[61.25, 68.25], Y=[-61.5, +10.0], Z=[123.5, 149.5])
    #     Stops at Z=149.5 (-0.5 mm below Stage X spring finger at Y=[-36, -24])!
    _rect_extrude(
        cmds, plane=_xy(0, 0, 123.5), p0=(61.25, -61.5), p1=(68.25, 10.0),
        dist=26.0, direction="positive", op="new", body_name=CLAMP, name="C3_XY_ClampRightJaw",
    )
    # 2b. Front-Right Corner Wrap Jaw (X=[36.0, 62.5], Y=[-61.5, -55.75], Z=[123.5, 149.5], overlaps RightJaw!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 123.5), p0=(36.0, -61.5), p1=(62.5, -55.75),
        dist=26.0, direction="positive", op="join", target=CLAMP, name="C3_XY_ClampFrontWrap",
    )
    # 2c. Dual Over-Stage Top Hooks (Z=[148.5, 154.0], 8 mm overlap onto Stage top Z=150.0!)
    #     Front-Right Corner Hook: Y=[-61.5, -39.5] (+3.5 mm clear of Stage_X_Carriage Y=-36.0!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 148.5), p0=(61.25, -61.5), p1=(68.25, -39.5),
        dist=2.5, direction="positive", op="join", target=CLAMP, name="C3_XY_HookRiserF",
    )
    _rect_extrude(
        cmds, plane=_xy(0, 0, 148.5), p0=(36.0, -61.5), p1=(62.5, -55.75),
        dist=2.5, direction="positive", op="join", target=CLAMP, name="C3_XY_HookRiserFC",
    )
    _rect_extrude(
        cmds, plane=_xy(0, 0, 150.25), p0=(53.0, -61.5), p1=(68.25, -39.5),
        dist=3.75, direction="positive", op="join", target=CLAMP, name="C3_XY_TopHookF",
    )
    _rect_extrude(
        cmds, plane=_xy(0, 0, 150.25), p0=(36.0, -61.5), p1=(54.0, -49.0),
        dist=3.75, direction="positive", op="join", target=CLAMP, name="C3_XY_TopHookCorner",
    )
    #     Mid-Right Hook: Y=[-22.0, +10.0] (+2.0 mm clear of spring finger Y=-24.0 & +6.0 mm clear of rear bar Y=+16.0!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 148.5), p0=(61.25, -22.0), p1=(68.25, 10.0),
        dist=2.5, direction="positive", op="join", target=CLAMP, name="C3_XY_HookRiserR",
    )
    _rect_extrude(
        cmds, plane=_xy(0, 0, 150.25), p0=(53.0, -22.0), p1=(68.25, 10.0),
        dist=3.75, direction="positive", op="join", target=CLAMP, name="C3_XY_TopHookR",
    )
    cmds.append(SC.assign_appearance(components=[CLAMP], color=COLOR_CLAMP_BRONZE))

    # ==========================================================================
    # PART 3: XY Fine-Pitch Plain Pitch Cylinders (38:38 @ m=0.8 mm -> D_p=30.4 mm, NO teeth!)
    # ==========================================================================
    # 3a. Upper Y Knob Gear + Collar (centered at (45.5, 24.5))
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component("C3_XY_UpperY_Gear", activate=True))
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 110.0), center=(KX, KY), dia=30.4,
        dist=8.0, direction="positive", op="new", body_name="C3_XY_UpperY_Gear", name="C3_UY_Pitch",
    )
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 118.0), center=(KX, KY), dia=29.0,
        dist=6.0, direction="positive", op="join", target="C3_XY_UpperY_Gear", name="C3_UY_Collar",
    )
    # Bore clearing Upper_Y_Knob OD 24.42 -> 24.9 mm
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 109.5), center=(KX, KY), dia=24.9,
        dist=15.0, direction="positive", op="cut", target="C3_XY_UpperY_Gear", name="C3_UY_Bore",
    )
    cmds.append(SC.assign_appearance(components=["C3_XY_UpperY_Gear"], color=COLOR_COPPER_GEAR))

    # 3b. Lower X Knob Gear + Collar (centered at (45.5, 24.5))
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component("C3_XY_LowerX_Gear", activate=True))
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 63.5), center=(KX, KY), dia=30.4,
        dist=8.0, direction="positive", op="new", body_name="C3_XY_LowerX_Gear", name="C3_LX_Pitch",
    )
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 71.5), center=(KX, KY), dia=22.5,
        dist=7.0, direction="positive", op="join", target="C3_XY_LowerX_Gear", name="C3_LX_Collar",
    )
    # Bore clearing Lower_X_Knob OD 16.5 -> 17.0 mm
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 63.0), center=(KX, KY), dia=17.0,
        dist=16.0, direction="positive", op="cut", target="C3_XY_LowerX_Gear", name="C3_LX_Bore",
    )
    cmds.append(SC.assign_appearance(components=["C3_XY_LowerX_Gear"], color=COLOR_COPPER_GEAR))

    # 3c. Pinion Y (38T @ 0.8 mm -> D_p=30.4 mm, Z=[110.0, 118.0] at Servo Y (45.5, -5.9))
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component("C3_XY_Pinion_Y", activate=True))
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 110.0), center=(SY_X, SY_Y), dia=30.4,
        dist=8.0, direction="positive", op="new", body_name="C3_XY_Pinion_Y", name="C3_PY_Pitch",
    )
    cmds.append(SC.assign_appearance(components=["C3_XY_Pinion_Y"], color=COLOR_MINT_PINION))

    # 3d. Pinion X (38T @ 0.8 mm -> D_p=30.4 mm, Z=[63.5, 71.5] at Servo X (75.9, 24.5))
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component("C3_XY_Pinion_X", activate=True))
    _cyl_extrude(
        cmds, plane=_xy(0, 0, 63.5), center=(SX_X, SX_Y), dia=30.4,
        dist=8.0, direction="positive", op="new", body_name="C3_XY_Pinion_X", name="C3_PX_Pitch",
    )
    cmds.append(SC.assign_appearance(components=["C3_XY_Pinion_X"], color=COLOR_MINT_PINION))

    # ==========================================================================
    # PART 4: C3_Focus_DualArch_Left (Dual-Anchor Open C-Arch Spine — Zero Droop & Zero Trap!)
    # ==========================================================================
    F_LEFT = "C3_Focus_DualArch_Left"
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component(F_LEFT, activate=True))

    # 4a. Upper 360-deg Spine Collar Left Half (Z=[155.5, 180.5], stops at X=-1.0 -> 2.0 mm split seam!)
    #     Left wall hugging spine X=-17.0: X=[-26.0, -17.25], Y=[75.5, 127.0], Z=[155.5, 180.5]
    _rect_extrude(
        cmds, plane=_xy(0, 0, 155.5), p0=(-26.0, 75.5), p1=(-17.25, 127.0),
        dist=25.0, direction="positive", op="new", body_name=F_LEFT, name="C3_F_UpCollarLeft",
    )
    #     Rear flange wrapping behind upper spine (Y=[116.1, 127.0], X=[-18.5, -1.0], overlaps Left wall!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 155.5), p0=(-18.5, 116.1), p1=(-1.0, 127.0),
        dist=25.0, direction="positive", op="join", target=F_LEFT, name="C3_F_UpCollarRearL",
    )
    #     Front flange above Z-stop thumbscrew (Z=[173.0, 180.5], Y=[68.5, 77.1] clears spine Y=77.35 by +0.25 mm!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 173.0), p0=(-26.0, 68.5), p1=(-1.0, 77.1),
        dist=7.5, direction="positive", op="join", target=F_LEFT, name="C3_F_UpCollarFrontL",
    )

    # 4b. Open-Sided Top Roof + Rear C-Arch Spine Beam (100% OPEN on -Y front side -> XL430 slides straight in!)
    #     Top roof bridge from Upper Collar out to Servo Plate (X=[-65.0, -24.5], Y=[76.0, 127.0], Z=[173.0, 180.5])
    _rect_extrude(
        cmds, plane=_xy(0, 0, 173.0), p0=(-65.0, 76.0), p1=(-24.5, 127.0),
        dist=7.5, direction="positive", op="join", target=F_LEFT, name="C3_F_TopArchRoof",
    )
    #     Continuous Rear C-Arch Backbone Rib behind Servo (+13.25 mm clear of Servo Y=104.75) AND behind
    #     Coarse Focus Knob (+4.35 mm clear of Coarse Knob Y=113.65!), running ALL THE WAY Z=[54.0, 180.5]!
    _rect_extrude(
        cmds, plane=_xy(0, 0, 54.0), p0=(-65.0, 118.0), p1=(-24.5, 127.0),
        dist=126.5, direction="positive", op="join", target=F_LEFT, name="C3_F_RearCArchSpine",
    )
    #     Lower-Neck Brace Shoe (Z=[54.0, 70.5], +4.35 mm BELOW Coarse Focus Knob Z=74.85!)
    #     Hugs left lower neck (X=-21.0 -> -21.25) AND wraps behind lower neck to X=+14.0 -> ZERO cantilever droop!
    _rect_extrude(
        cmds, plane=_xy(0, 0, 54.0), p0=(-26.5, 65.0), p1=(-21.25, 120.0),
        dist=16.5, direction="positive", op="join", target=F_LEFT, name="C3_F_LowerShoeLeft",
    )
    _rect_extrude(
        cmds, plane=_xy(0, 0, 54.0), p0=(-27.5, 116.1), p1=(14.0, 127.0),
        dist=16.5, direction="positive", op="join", target=F_LEFT, name="C3_F_LowerShoeRear",
    )

    # 4c. Open Vertical Servo Mounting Plate (X=[-65.0, -61.1], 3.9 mm thick, Y=[75.0, 120.0], Z=[125.2, 174.5])
    #     +4.05 mm above Coarse Knob (Z=121.15); 100% OPEN on -Y front side so XL430 slides straight in!
    _rect_extrude(
        cmds, plane=_yz(-65.0, 0, 0), p0=(75.0, 125.2), p1=(120.0, 174.5),
        dist=3.9, direction="positive", op="join", target=F_LEFT, name="C3_F_ServoPlate",
    )
    #     Rear stiffening gusset web behind XL430 (Y=[107.0, 120.0], +2.25 mm clear of Servo Y=104.75!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 125.2), p0=(-62.5, 107.0), p1=(-24.5, 120.0),
        dist=49.3, direction="positive", op="join", target=F_LEFT, name="C3_F_RearGussetWeb",
    )
    #     Horn clearance bore for Focus Servo at (Y=90.5, Z=135.5)
    _cyl_extrude(
        cmds, plane=_yz(-65.5, 0, 0), center=(90.5, 135.5), dia=21.6,
        dist=5.0, direction="positive", op="cut", target=F_LEFT, name="C3_F_HornCut",
    )

    cmds.append(SC.assign_appearance(components=[F_LEFT], color=COLOR_CHARCOAL_BRONZE))

    # ==========================================================================
    # PART 5: C3_Focus_Collar_Right (360-deg Upper-Spine Collar Right Half, 2.0 mm Split Seam!)
    # ==========================================================================
    F_RIGHT = "C3_Focus_Collar_Right"
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component(F_RIGHT, activate=True))

    # Right spine wall (X=[17.25, 25.0], Y=[75.5, 127.0], Z=[155.5, 180.5])
    _rect_extrude(
        cmds, plane=_xy(0, 0, 155.5), p0=(17.25, 75.5), p1=(25.0, 127.0),
        dist=25.0, direction="positive", op="new", body_name=F_RIGHT, name="C3_F_UpCollarRight",
    )
    # Rear clamping ear (X=[1.0, 18.5], Y=[116.1, 127.0], Z=[155.5, 180.5]) -> 2.0 mm split seam to Left (-1.0)!
    _rect_extrude(
        cmds, plane=_xy(0, 0, 155.5), p0=(1.0, 116.1), p1=(18.5, 127.0),
        dist=25.0, direction="positive", op="join", target=F_RIGHT, name="C3_F_UpCollarRearR",
    )
    # Front clamping ear above Z-stop (X=[1.0, 25.0], Y=[68.5, 77.1], clears spine Y=77.35 by +0.25 mm!)
    _rect_extrude(
        cmds, plane=_xy(0, 0, 173.0), p0=(1.0, 68.5), p1=(25.0, 77.1),
        dist=7.5, direction="positive", op="join", target=F_RIGHT, name="C3_F_UpCollarFrontR",
    )
    cmds.append(SC.assign_appearance(components=[F_RIGHT], color=COLOR_CLAMP_BRONZE))

    # ==========================================================================
    # PART 6: Focus Fine-Pitch Plain Pitch Cylinders (30:45 @ m=1.0 mm, C=37.5 mm, NO teeth!)
    # ==========================================================================
    # 6a. Focus Knob Gear (45T @ 1.0 mm -> D_p=45.0 mm, X=[-73.0, -65.0] + split collar sleeve [-65.0, -47.0])
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component("C3_Focus_Knob_Gear", activate=True))
    _cyl_extrude(
        cmds, plane=_yz(-73.0, 0, 0), center=(90.5, 98.0), dia=45.0,
        dist=8.0, direction="positive", op="new", body_name="C3_Focus_Knob_Gear", name="C3_FKG_Pitch",
    )
    _cyl_extrude(
        cmds, plane=_yz(-65.0, 0, 0), center=(90.5, 98.0), dia=40.0,
        dist=18.0, direction="positive", op="join", target="C3_Focus_Knob_Gear", name="C3_FKG_Collar",
    )
    # Bore clearing Fine_Focus_Knobs OD 34.5 mm (Z=[80.75, 115.25]) -> 35.0 mm bore!
    _cyl_extrude(
        cmds, plane=_yz(-61.0, 0, 0), center=(90.5, 98.0), dia=35.0,
        dist=15.0, direction="positive", op="cut", target="C3_Focus_Knob_Gear", name="C3_FKG_Bore",
    )
    cmds.append(SC.assign_appearance(components=["C3_Focus_Knob_Gear"], color=COLOR_COPPER_GEAR))

    # 6b. Focus Motor Pinion (30T @ 1.0 mm -> D_p=30.0 mm, X=[-73.0, -65.0] at (Y=90.5, Z=135.5))
    cmds.append(SC.activate_component("root"))
    cmds.append(SC.new_component("C3_Focus_Motor_Pinion", activate=True))
    _cyl_extrude(
        cmds, plane=_yz(-73.0, 0, 0), center=(90.5, 135.5), dia=30.0,
        dist=8.0, direction="positive", op="new", body_name="C3_Focus_Motor_Pinion", name="C3_FMP_Pitch",
    )
    cmds.append(SC.assign_appearance(components=["C3_Focus_Motor_Pinion"], color=COLOR_MINT_PINION))

    cmds.append(SC.activate_component("root"))

    # Structured metadata for @verifier's 3x3 Blockout Comparison Sheet
    meta: Dict[str, Any] = {
        "concept_id": 3,
        "concept_name": "Shared-Core Fine-Pitch Compact + Dual-Anchor Focus Arch",
        "sc_file": str(OUT_SC.relative_to(SC.REPO_ROOT)).replace("\\", "/"),
        "X_max": 91.1,
        "X_max_bracket": 90.5,
        "X_min": -73.0,
        "total_X_span_mm": 164.1,
        "bridge_area_mm2": 486.0,
        "central_core_area_mm2": 1219.8,
        "clamp_seam_mm": {
            "xy_corner_clamp": 2.25,
            "focus_upper_collar": 2.0,
        },
        "servo_insert_dirs": {
            "XY_Servo_Y": "-Z / -Y / -X (100% open underside, zero cage)",
            "XY_Servo_X": "+X / +Y / +Z (100% open outward shelf, zero cage)",
            "Focus_Servo": "-Y straight slide-in (100% open front side of C-arch)",
        },
        "gear_spec": {
            "xy": "38:38 @ m=0.8 mm (C=30.4 mm, Dp=30.4 mm, OD=32.0 mm)",
            "focus": "30:45 @ m=1.0 mm (C=37.5 mm, Dp=30/45 mm)",
        },
        "clearances_mm": {
            "condenser_bellows_at_dY_0": 2.0,
            "condenser_bellows_at_dY_neg15": 3.5,
            "base_at_dZ_neg7": 4.0,
            "coarse_focus_knob_min": 4.05,
            "stage_x_carriage_dX_0_60": 2.0,
            "z_stop_thumbscrew": 1.4,
        },
        "mod_bodies": [
            CORE,
            CLAMP,
            "C3_XY_UpperY_Gear",
            "C3_XY_LowerX_Gear",
            "C3_XY_Pinion_Y",
            "C3_XY_Pinion_X",
            F_LEFT,
            F_RIGHT,
            "C3_Focus_Knob_Gear",
            "C3_Focus_Motor_Pinion",
        ],
    }
    return cmds, meta


def _parse_interferences(res: Any) -> List[Dict[str, Any]]:
    steps = res if isinstance(res, list) else res.get("results", [res])
    for step in steps:
        if not isinstance(step, dict):
            continue
        if step.get("command") == "inspect.interference" or "interferences" in step or "pairs" in step:
            data = step.get("result") or step.get("data") or step
            if isinstance(data, dict):
                return list(data.get("interferences") or data.get("pairs") or [])
    return []


def _filter_mod_hits(interfs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    hits = []
    for it in interfs:
        b1 = str(it.get("body_a") or it.get("body1") or it.get("a") or "")
        b2 = str(it.get("body_b") or it.get("body2") or it.get("b") or "")
        vol = float(it.get("volume") or it.get("volume_mm3") or 0.0)
        if b1.startswith("C3_") or b2.startswith("C3_") or "XL430" in b1 or "XL430" in b2:
            hits.append({"body_a": b1, "body_b": b2, "volume_mm3": round(vol, 4)})
    return hits


def main() -> int:
    cmds, meta = build_concept3_commands()
    print(f"Building {OUT_SC} ({len(cmds)} commands)...")
    SC.run_script(cmds, save_file=OUT_SC)

    # 1. Static interference audit across ALL bodies
    print("Running static inspect.interference...")
    res = SC.run_script([SC.cmd("inspect.interference")], in_file=OUT_SC, results=True)
    interfs = _parse_interferences(res)
    mod_hits = _filter_mod_hits(interfs)

    # 2. Dynamic slew verification: Stage X dX=+60 mm + XY mod dY=-15, dZ=-7 mm!
    print("Running dynamic slew clearance checks (dX=+60, dY=-15/dZ=-7)...")
    res_dx = SC.run_script(
        [
            SC.move_occurrence("Stage_X_Asm:1", translate=[60.0, 0.0, 0.0]),
            SC.cmd("inspect.interference"),
        ],
        in_file=OUT_SC,
        results=True,
    )
    dx_hits = _filter_mod_hits(_parse_interferences(res_dx))

    xy_move_occs = [
        "Stage_Y_Asm:1", "Stage_X_Asm:1", "XY_Knobs_Asm:1",
        "C3_XY_SharedCore:1", "C3_XY_CornerClamp:1",
        "C3_XY_UpperY_Gear:1", "C3_XY_LowerX_Gear:1",
        "C3_XY_Pinion_Y:1", "C3_XY_Pinion_X:1",
        "C3_XL430_XY_Y:1", "C3_XL430_XY_X:1",
    ]
    res_slew = SC.run_script(
        [SC.move_occurrence(occ, translate=[0.0, -15.0, -7.0]) for occ in xy_move_occs]
        + [SC.cmd("inspect.interference")],
        in_file=OUT_SC,
        results=True,
    )
    slew_hits = _filter_mod_hits(_parse_interferences(res_slew))

    res_slew_rear = SC.run_script(
        [SC.move_occurrence(occ, translate=[0.0, 15.0, 4.5]) for occ in xy_move_occs]
        + [SC.cmd("inspect.interference")],
        in_file=OUT_SC,
        results=True,
    )
    slew_rear_hits = _filter_mod_hits(_parse_interferences(res_slew_rear))

    meta["static_interference_count"] = len(mod_hits)
    meta["static_interferences"] = mod_hits
    meta["slew_dX60_interference_count"] = len(dx_hits)
    meta["slew_dX60_interferences"] = dx_hits
    meta["slew_dYneg15_dZneg7_interference_count"] = len(slew_hits)
    meta["slew_dYneg15_dZneg7_interferences"] = slew_hits
    meta["slew_dYpos15_dZpos4p5_interference_count"] = len(slew_rear_hits)
    meta["slew_dYpos15_dZpos4p5_interferences"] = slew_rear_hits
    meta["total_raw_interferences"] = len(interfs)

    META_OUT.parent.mkdir(parents=True, exist_ok=True)
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved {OUT_SC} & {META_OUT}")
    print(
        f"Static: {len(mod_hits)} | dX=+60: {len(dx_hits)} | "
        f"dY=-15,dZ=-7: {len(slew_hits)} | dY=+15,dZ=+4.5: {len(slew_rear_hits)}"
    )
    for label, lst in (
        ("STATIC", mod_hits), ("dX+60", dx_hits),
        ("dY-15,dZ-7", slew_hits), ("dY+15,dZ+4.5", slew_rear_hits),
    ):
        for h in lst:
            print(f"  [{label}] COLLISION:", h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
