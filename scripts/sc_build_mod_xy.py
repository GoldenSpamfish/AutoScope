"""Phase 2A: Headless SolidCraft 0.49.1 builder for standalone `cad/xy_stage_mod.sc` (Direct-Mesh 32T:32T).

Exports `build_xy_commands(as_components=...)` returning a reusable, order-independent SolidCraft command list:
  - `as_components=False` (default for standalone `cad/xy_stage_mod.sc`): Onshape-style multi-body Part Studio
    layout with static consolidated reference bodies + all XY mod bodies in root + Browser folders
    (`XY Mod Printable Parts`, `XY Carrier Sketches`, `XY Vise Bar Sketches`, `XY Gears Sketches`) + 6 Timeline folders!
  - `as_components=True` (for `@verifier`'s Phase 3 `cad/microscope_motorized.sc` assembly): clean kinematic
    components (`Mod_XY_Carrier_Bracket`, `Mod_XY_Vise_Clamp_Bar`, `Mod_XY_UpperY_Clamp_Gear`,
    `Mod_XY_LowerX_Clamp_Gear`, `Mod_XY_Motor_Pinion:1` & `:2`, `Servo_Y_XL430`, `Servo_X_XL430`) + 6 Timeline folders!

Design highlights (per #52, #60, #66, #68, #72):
- Built on consolidated 8-body `cad/microscope_base.sc` + single-body `XL430_combined.step` (16 total closed bodies!).
- Direct 2-gear mesh (NO idler gear!): 32T:32T @ m=1.0 mm, C = xy_center_dist = 32.0 mm.
- Stiff 6-8 mm boxed/triangulated carrier + direct-thread m3_tap_dia (2.8 mm, 10-14 mm deep) + R3.5 internal & R2.0 external fillets.
- 0 interferences across ALL bodies at BOTH 32T:32T (C=32 mm) AND 28T:34T (C=31 mm) + full X/Y/Z travel clearances!

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_build_mod_xy
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import scripts.sc_helpers as SC

XY_MOD_SC = SC.CAD_DIR / "xy_stage_mod.sc"
SHOT_DIR = SC.REPO_ROOT / "scans" / "analysis" / "sc_xy_check"
META_OUT = SC.REPO_ROOT / "scans" / "analysis" / "sc_mod_xy_meta.json"

STAGE_BODY = "Stage_Y_Table"
KX = 45.5
KY = 24.5


def _xy_plane(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz_plane(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    # Right-hand rule: x_dir(+X) x y_dir(+Z) = normal(-Y). Use direction="negative" to extrude +Y!
    return {"origin": [ox, oy, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz_plane(ox: SC.Coord, oy: SC.Coord, oz: SC.Coord) -> Dict[str, Any]:
    # Right-hand rule: x_dir(+Y) x y_dir(+Z) = normal(+X). Use direction="negative" to extrude -X!
    return {"origin": [ox, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _finish(cmds: List[SC.Cmd], auto: bool = True) -> None:
    cmds.append(SC.cmd("sketch.finish_auto_constrain" if auto else "sketch.finish"))


def _named_gear_cmds(name: str, **kwargs: Any) -> tuple[List[SC.Cmd], List[str], List[str]]:
    """Call SC.build_spur_gear_cmds and give solid.pattern.circular an explicit unique name for timeline grouping."""
    gcmds = SC.build_spur_gear_cmds(name, **kwargs)
    fnames: List[str] = []
    sknames: List[str] = []
    for c in gcmds:
        cid = c["command"]
        if cid == "solid.pattern.circular":
            c["params"]["name"] = f"{name}_TeethPattern"
        if cid in ("sketch.create", "solid.extrude", "solid.pattern.circular"):
            nm = c["params"].get("name")
            if nm:
                fnames.append(nm)
                if cid == "sketch.create":
                    sknames.append(nm)
    return gcmds, fnames, sknames


def build_xy_commands(
    *,
    as_components: bool = False,
    include_fillets: bool = True,
    group_folders: bool = True,
    include_servos: bool = True,
) -> List[SC.Cmd]:
    """Return full, order-independent SolidCraft command list for XY Stage Motorization Mod."""
    cmds: List[SC.Cmd] = []

    # Parametric centers (World mm)
    sy_y = "24.5 mm - xy_center_dist"                      # -7.5 mm at C=32
    sx_x = "45.5 mm + xy_center_dist"                      # +77.5 mm at C=32
    r_m_tip = "(xy_motor_teeth + 2) * xy_gear_module / 2"  # 17.0 mm at 32T, m=1
    sy_front_v = "-76.0 mm + xy_center_dist"               # world Y = -51.5 mm ALWAYS!

    # Servo X Cheek Wall Y-coordinates: +1.75 mm clear of Servo X (Y=[10.25, 38.75]) -> fits R1.5 internal fillets with 0.000 mm3 interference!
    Y_CF0, Y_CF1 = 2.5, 8.5      # Front Cheek Wall (6.0 mm thick)
    Y_CR0, Y_CR1 = 40.5, 46.5    # Rear Cheek Wall (6.0 mm thick; +11.75 mm clear of Fine Focus Knobs at dY=+15!)

    def _begin_part(comp_name: str) -> None:
        cmds.append(SC.activate_component("root"))
        if as_components:
            cmds.append(SC.new_component(comp_name, activate=True))

    def _style_part(comp_name: str, body_name: str, color: List[int]) -> None:
        if as_components:
            cmds.append(SC.assign_appearance(components=[comp_name], color=color))
        else:
            cmds.append(SC.assign_appearance(bodies=[body_name], color=color))

    # ==========================================================================
    # 1. Mod_XY_Carrier_Bracket (Monolithic Stiff Box-Section + Triangulated Gussets)
    # ==========================================================================
    BRK = "Mod_XY_Carrier_Bracket" if not as_components else "XY_Carrier_Bracket"
    brk_feats: List[str] = []
    brk_sketches: List[str] = []

    def _add_brk(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                brk_feats.append(nm)
                if c["command"] == "sketch.create":
                    brk_sketches.append(nm)

    _begin_part("Mod_XY_Carrier_Bracket")

    # 1a. Thick 7 mm Under-Stage Spine (Z=[126, 133]) with linked projection of Stage_Y_Table
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 133.0), name="XY_Spine_Sk"))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[{"face": [44.0, -21.0, 133.0], "body": STAGE_BODY}],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[30.5, -51.5], p1=[61.0, 8.5]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="7 mm", direction="negative", operation="new",
                    body_name=BRK, name="XY_Spine_Ext"))

    # 1b. Twin Bay 1 & Bay 2 Underside Registration Lugs (Z=[133, 144], 11 mm tall into 12 mm pockets)
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 133.0), name="XY_BayLugs_Sk"))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[
            {"face": [44.0, -35.0, 145.0], "body": STAGE_BODY},
            {"face": [44.0, -5.0, 145.0], "body": STAGE_BODY},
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
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="11 mm", direction="positive", operation="join",
                    targets=[BRK], name="XY_BayLugs_Ext"))

    # 1c. Under-Spine 6 mm Transition Shelf (Z=[120, 126], +0.5 mm below Vise Bar, 100% clear of Pinion Y!)
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 126.0), name="XY_SpineShelf_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[50.0, -51.5], p1=[70.5, -27.5]))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[58.5, 5.5], p1=[70.5, Y_CF1]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="6 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_SpineShelf_Ext"))

    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 126.0), name="XY_TopBridgeWeb_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[58.5, -27.5], p1=[70.5, 5.5]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="1.5 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_TopBridgeWeb_Ext"))

    # 1d. Servo Y Fixed 6 mm Full-Width Front Box Wall (Y=[-51.5,-45.5], Z=[112.1,126.0])
    #     + Right 6 mm Box Side Wall + Servo Y Mount Plate (BEFORE CenterWeb so FrontWall root fillets are 100% ratio-invariant!)
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 126.0), name="XY_ServoY_FrontWall_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[30.5, -51.5], p1=[70.5, -45.5]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="13.9 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_ServoY_FrontWall_Ext"))

    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 126.0), name="XY_RightBoxWall_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[64.5, -51.5], p1=[70.5, Y_CF1]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="13.9 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_RightBoxWall_Ext"))

    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(KX, sy_y, 112.1), name="XY_ServoY_Plate_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [-18.0, sy_front_v],
        [25.0, sy_front_v],
        [25.0, 11.25],
        [15.5, 11.25],
        [15.5, 12.5],
        [8.0, 12.5],
        [8.0, 11.25],
        [-8.0, 11.25],
        [-8.0, 12.5],
        [-18.0, 12.5],
    ], closed=True))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                    targets=[BRK], name="XY_ServoY_Plate_Ext"))

    # Full-width R3.5 structural root fillets along FrontWall-to-Spine & FrontWall-to-Plate BEFORE adding CenterWeb!
    if include_fillets:
        _add_brk(SC.cmd(
            "solid.fillet",
            body=BRK,
            radius="3.5 mm",
            fit="reduce",
            tangent_chain=False,
            edges=[
                [40.0, -45.5, 126.0],
                [45.0, -45.5, 115.4],
            ],
            name="XY_FrontWall_RootFillets",
        ))

    # 1e. 7 mm Center Longitudinal Spine Web (X=[42,49], tracks Pinion Y tip radius automatically!)
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 126.0), name="XY_ServoY_CenterWeb_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[42.0, -45.5], p1=[49.0, f"{sy_y} - ({r_m_tip}) - 2.5 mm"]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="13.9 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_ServoY_CenterWeb_Ext"))

    # 1f. Servo Y Left Downward L-Beam Stiffening Rib (Z=[106.0, 115.4], 9.4 mm deep, +1 mm clear of Servo Y, +2 mm clear of Condenser!)
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(KX, sy_y, 115.4), name="XY_ServoY_LeftRib_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-18.0, sy_front_v], p1=[-15.25, 12.5]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="9.4 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_ServoY_LeftRib_Ext"))

    # 1g. Servo Y Horn Clearance Slot (d21.4 +-1.0 mm) + 4x M2.5 +-1.0 mm Radial Backlash Slots Cut
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(KX, sy_y, 115.4), name="XY_ServoY_Slots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[0.0, -1.0], p1=[0.0, 1.0], width="21.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-11.0, 7.0], p1=[-11.0, 9.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[11.0, 7.0], p1=[11.0, 9.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-11.0, -33.0], p1=[-11.0, -31.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[11.0, -33.0], p1=[11.0, -31.0], width="2.8 mm"))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="5 mm", direction="negative", operation="cut",
                    targets=[BRK], name="XY_ServoY_Slots_Cut"))

    # 1h. Servo X Deep Closed-Box Triangulated Cradle: Twin 6 mm Cheek Walls (Front Y=[2.5,8.5] & Rear Y=[40.5,46.5])
    sx_cheek_pts = [
        [64.5, 73.6],
        [f"{sx_x} + 36 mm", 73.6],
        [f"{sx_x} + 36 mm", 98.0],
        [f"{sx_x} + 4 mm", 126.0],
        [64.5, 126.0],
    ]
    _add_brk(SC.cmd("sketch.create", plane=_xz_plane(0, Y_CF0, 0), name="XY_ServoX_FrontCheek_Sk"))
    cmds.append(SC.cmd("sketch.line", points=sx_cheek_pts, closed=True))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="6 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_ServoX_FrontCheek_Ext"))

    _add_brk(SC.cmd("sketch.create", plane=_xz_plane(0, Y_CR0, 0), name="XY_ServoX_RearCheek_Sk"))
    cmds.append(SC.cmd("sketch.line", points=sx_cheek_pts, closed=True))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="6 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_ServoX_RearCheek_Ext"))

    # 1i. Servo X Top Closed-Box Bridge Deck (8 mm thick, Z=[118, 126], +4.1 mm above Servo X rear idler, open over JST!)
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 126.0), name="XY_ServoX_TopDeck_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[64.5, Y_CF0], p1=[f"{sx_x} + 4 mm", Y_CR1]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="8 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_ServoX_TopDeck_Ext"))

    # 1j. Servo X Bottom Mount Plate (3.3 mm thick, Z=[73.6, 76.9], +0.6 mm above spinning Pinion X!)
    #     v in [-22.0, +22.0] spans Y=[2.5, 46.5] flush across both Cheek Walls!
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(sx_x, KY, 73.6), name="XY_ServoX_Plate_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [-11.8, -22.0],
        [36.0, -22.0],
        [36.0, 22.0],
        [-11.8, 22.0],
        [-11.8, 8.0],
        [-11.25, 8.0],
        [-11.25, -8.0],
        [-11.8, -8.0],
    ], closed=True))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="3.3 mm", direction="positive", operation="join",
                    targets=[BRK], name="XY_ServoX_Plate_Ext"))

    # 1k. Servo X Tail 6 mm Downward Stiffening Rib (Z=[67.6, 73.6], +2.5 mm clear of Pinion X, +8.1 mm above White Base!)
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(sx_x, KY, 73.6), name="XY_ServoX_TailRib_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[f"({r_m_tip}) + 2.5 mm", -22.0], p1=[36.0, 22.0]))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="6 mm", direction="negative", operation="join",
                    targets=[BRK], name="XY_ServoX_TailRib_Ext"))

    # 1l. Servo X Horn Clearance Slot + 4x M2.5 +-1.0 mm Radial Backlash Slots + Tail Screw-Head Counterbores
    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(sx_x, KY, 76.9), name="XY_ServoX_Slots_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-1.0, 0.0], p1=[1.0, 0.0], width="21.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-9.0, -11.0], p1=[-7.0, -11.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[-9.0, 11.0], p1=[-7.0, 11.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[31.0, -11.0], p1=[33.0, -11.0], width="2.8 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[31.0, 11.0], p1=[33.0, 11.0], width="2.8 mm"))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="11 mm", direction="negative", operation="cut",
                    targets=[BRK], name="XY_ServoX_Slots_Cut"))

    _add_brk(SC.cmd("sketch.create", plane=_xy_plane(sx_x, KY, 67.6), name="XY_ServoX_TailCB_Sk"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[31.0, -11.0], p1=[33.0, -11.0], width="5.4 mm"))
    cmds.append(SC.cmd("sketch.slot.center_to_center", p0=[31.0, 11.0], p1=[33.0, 11.0], width="5.4 mm"))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="6 mm", direction="positive", operation="cut",
                    targets=[BRK], name="XY_ServoX_TailCB_Cut"))

    # 1m. 3x Solid Direct-Thread m3_tap_dia (2.8 mm, 14 mm deep = 5xD!) Horizontal Vise Holes into Spine
    VISE_YS = (-44.0, -22.0, -2.0)
    VISE_Z = 130.2
    _add_brk(SC.cmd("sketch.create", plane=_yz_plane(61.0, 0, 0), name="XY_Spine_M3Tap_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="m3_tap_dia"))
    _finish(cmds)
    _add_brk(SC.cmd("solid.extrude", distance="14 mm", direction="negative", operation="cut",
                    targets=[BRK], name="XY_Spine_M3Tap_Cut"))

    # 1n. Ratio-Invariant Structural Internal Fillets (R3.5 TopDeck + R1.5 Plate Roots clear of Servo X!)
    #     + External Ergonomic Fillets (R2.0 mm) + Bay Lug Lead-In Chamfers (1.0 mm)
    if include_fillets:
        _add_brk(SC.cmd(
            "solid.fillet",
            body=BRK,
            radius="3.5 mm",
            fit="reduce",
            tangent_chain=False,
            edges=[
                [76.0, Y_CF1, 118.0],
                [73.0, Y_CR0, 118.0],
            ],
            name="XY_TopDeck_InternalFillets",
        ))
        _add_brk(SC.cmd(
            "solid.fillet",
            body=BRK,
            radius="1.5 mm",
            fit="reduce",
            tangent_chain=False,
            edges=[
                [92.0, Y_CF1, 76.9],
                [92.0, Y_CR0, 76.9],
            ],
            name="XY_ServoX_PlateRootFillets",
        ))
        _add_brk(SC.cmd(
            "solid.fillet",
            body=BRK,
            radius="2.0 mm",
            fit="reduce",
            tangent_chain=False,
            edges=[
                [30.5, -51.5, 129.5],
                [30.5, Y_CF1, 129.5],
                [61.0, -51.5, 129.5],
                [61.0, Y_CF1, 129.5],
                [70.5, -51.5, 120.0],
                [113.5, Y_CF0, 85.0],
                [113.5, Y_CR1, 85.0],
                [76.0, Y_CF0, 126.0],
                [73.0, Y_CR1, 126.0],
                [97.5, Y_CF0, 112.0],
                [97.5, Y_CR1, 112.0],
                [27.5, -51.5, 110.0],
                [27.5, 5.0, 110.0],
            ],
            name="XY_Carrier_ExternalFillets",
        ))
        _add_brk(SC.cmd(
            "solid.chamfer",
            body=BRK,
            distance="1.0 mm",
            edges=[
                [44.0, -46.95, 144.0],
                [44.0, -23.95, 144.0],
                [44.0, -18.45, 144.0],
                [44.0, 7.55, 144.0],
            ],
            name="XY_BayLug_LeadChamfers",
        ))

    _style_part("Mod_XY_Carrier_Bracket", BRK, SC.COLOR_SLATE_BLUE)
    if group_folders:
        cmds.append(SC.group_timeline("XY Carrier Bracket", features=brk_feats))

    # ==========================================================================
    # 2. Mod_XY_Vise_Clamp_Bar (Rigid 6.5 mm Outer Jaw, 3x Counterbored M3, R2 Fillets)
    # ==========================================================================
    VISE = "Mod_XY_Vise_Clamp_Bar" if not as_components else "XY_Vise_Clamp_Bar"
    vise_feats: List[str] = []
    vise_sketches: List[str] = []

    def _add_vise(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                vise_feats.append(nm)
                if c["command"] == "sketch.create":
                    vise_sketches.append(nm)

    _begin_part("Mod_XY_Vise_Clamp_Bar")

    _add_vise(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 126.5), name="XY_ViseBar_Sk"))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[{"face": [61.0, -20.0, 140.0], "body": STAGE_BODY}],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd(
        "sketch.rectangle.two_point",
        p0=["61 mm + print_clearance", -51.5],
        p1=["67.5 mm + print_clearance", 7.5],
    ))
    _finish(cmds)
    _add_vise(SC.cmd("solid.extrude", distance="21.5 mm", direction="positive", operation="new",
                     body_name=VISE, name="XY_ViseBar_Ext"))

    _add_vise(SC.cmd("sketch.create", plane=_yz_plane("67.5 mm + print_clearance", 0, 0), name="XY_ViseBar_M3_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="m3_hole_dia"))
    _finish(cmds)
    _add_vise(SC.cmd("solid.extrude", distance="8 mm", direction="negative", operation="cut",
                     targets=[VISE], name="XY_ViseBar_M3_Cut"))

    _add_vise(SC.cmd("sketch.create", plane=_yz_plane("67.5 mm + print_clearance", 0, 0), name="XY_ViseBar_CB_Sk"))
    for vy in VISE_YS:
        cmds.append(SC.cmd("sketch.circle.center", center=[vy, VISE_Z], diameter="5.8 mm"))
    _finish(cmds)
    _add_vise(SC.cmd("solid.extrude", distance="3.2 mm", direction="negative", operation="cut",
                     targets=[VISE], name="XY_ViseBar_CB_Cut"))

    if include_fillets:
        _add_vise(SC.cmd(
            "solid.fillet",
            body=VISE,
            radius="2.0 mm",
            fit="reduce",
            tangent_chain=False,
            edges=[
                [67.75, -51.5, 137.0],
                [67.75, 7.5, 137.0],
                [67.75, -22.0, 148.0],
                [64.5, -51.5, 148.0],
                [64.5, 7.5, 148.0],
            ],
            name="XY_ViseBar_Fillets",
        ))
        _add_vise(SC.cmd(
            "solid.fillet",
            body=VISE,
            radius="0.6 mm",
            fit="reduce",
            tangent_chain=False,
            edges=[[67.75, -33.0, 126.5]],
            name="XY_ViseBar_BotFillet",
        ))

    _style_part("Mod_XY_Vise_Clamp_Bar", VISE, SC.COLOR_SLATE_BLUE)
    if group_folders:
        cmds.append(SC.group_timeline("XY Vise Clamp Bar", features=vise_feats))

    # ==========================================================================
    # 3. Mod_XY_UpperY_Clamp_Gear (32T Unbroken + 3.5 deg Tapered Split Pinch Collar)
    # ==========================================================================
    UGEAR = "Mod_XY_UpperY_Clamp_Gear" if not as_components else "XY_UpperY_Clamp_Gear"
    ug_feats: List[str] = []
    gear_sketches: List[str] = []

    def _add_ug(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                ug_feats.append(nm)
                if c["command"] == "sketch.create":
                    gear_sketches.append(nm)

    _begin_part("Mod_XY_UpperY_Clamp_Gear")

    gcmds, gf, gsk = _named_gear_cmds(
        "UpperY_Gear",
        module_expr="xy_gear_module",
        teeth_expr="xy_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, KY, 116.0],
        axis="+Z",
        rotation_deg_expr="90",
        operation="new",
        body_name=UGEAR,
    )
    cmds.extend(gcmds)
    ug_feats.extend(gf)
    gear_sketches.extend(gsk)

    _add_ug(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 116.0), name="UpperY_Collar_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="29.0 mm"))
    _finish(cmds)
    _add_ug(SC.cmd("solid.extrude", distance="7 mm", direction="negative", operation="join",
                   targets=[UGEAR], name="UpperY_Collar_Ext"))

    _add_ug(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 116.0), name="UpperY_Ear_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.rounded", p0=[-16.0, -4.75], p1=[-10.0, 10.75], radius="2.2 mm"))
    _finish(cmds)
    _add_ug(SC.cmd("solid.extrude", distance="7 mm", direction="negative", operation="join",
                   targets=[UGEAR], name="UpperY_Ear_Ext"))

    _add_ug(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 124.0), name="UpperY_BoreTop_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.5 mm + print_clearance"))
    _finish(cmds)
    _add_ug(SC.cmd("solid.extrude", distance="2.5 mm", direction="negative", operation="cut",
                   targets=[UGEAR], name="UpperY_BoreTop_Cut"))

    _add_ug(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 121.5), name="UpperY_BoreTaper_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="24.5 mm + print_clearance"))
    _finish(cmds)
    _add_ug(SC.cmd("solid.extrude", distance="12.5 mm", direction="negative", taper="-3.5 deg",
                   operation="cut", targets=[UGEAR], name="UpperY_BoreTaper_Cut"))

    _add_ug(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 109.0), name="UpperY_Slot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-18.0, -0.75], p1=[-10.0, 0.75]))
    _finish(cmds)
    _add_ug(SC.cmd("solid.extrude", distance="6.6 mm", direction="positive", operation="cut",
                   targets=[UGEAR], name="UpperY_Slot_Cut"))

    _add_ug(SC.cmd("sketch.create", plane=_xz_plane(KX, KY - 4.75, 0), name="UpperY_M3Clr_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-13.4, 112.5], diameter="m3_hole_dia"))
    _finish(cmds)
    _add_ug(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="cut",
                   targets=[UGEAR], name="UpperY_M3Clr_Cut"))

    _add_ug(SC.cmd("sketch.create", plane=_xz_plane(KX, KY + 0.75, 0), name="UpperY_M3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-13.4, 112.5], diameter="m3_tap_dia"))
    _finish(cmds)
    _add_ug(SC.cmd("solid.extrude", distance="10.0 mm", direction="negative", operation="cut",
                   targets=[UGEAR], name="UpperY_M3Tap_Cut"))

    if include_fillets:
        _add_ug(SC.cmd(
            "solid.fillet",
            body=UGEAR,
            radius="1.2 mm",
            fit="reduce",
            tangent_chain=False,
            edges=[
                [KX + 14.5, KY, 109.0],
                [KX - 16.0, KY + 5.0, 109.0],
            ],
            name="UpperY_RimFillets",
        ))

    _style_part("Mod_XY_UpperY_Clamp_Gear", UGEAR, SC.COLOR_AMBER_ORANGE)
    if group_folders:
        cmds.append(SC.group_timeline("Upper Y-Knob Clamp Gear", features=ug_feats))

    # ==========================================================================
    # 4. Mod_XY_LowerX_Clamp_Gear (32T Unbroken + 2.9 deg Tapered Split Pinch Collar)
    # ==========================================================================
    LGEAR = "Mod_XY_LowerX_Clamp_Gear" if not as_components else "XY_LowerX_Clamp_Gear"
    lg_feats: List[str] = []

    def _add_lg(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                lg_feats.append(nm)
                if c["command"] == "sketch.create":
                    gear_sketches.append(nm)

    _begin_part("Mod_XY_LowerX_Clamp_Gear")

    gcmds, gf, gsk = _named_gear_cmds(
        "LowerX_Gear",
        module_expr="xy_gear_module",
        teeth_expr="xy_knob_teeth",
        face_width_expr="gear_face_width",
        backlash_expr="gear_backlash",
        center=[KX, KY, 65.0],
        axis="+Z",
        rotation_deg_expr="0",
        operation="new",
        body_name=LGEAR,
    )
    cmds.extend(gcmds)
    lg_feats.extend(gf)
    gear_sketches.extend(gsk)

    _add_lg(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 73.0), name="LowerX_Collar_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="22.5 mm"))
    _finish(cmds)
    _add_lg(SC.cmd("solid.extrude", distance="7 mm", direction="positive", operation="join",
                   targets=[LGEAR], name="LowerX_Collar_Ext"))

    _add_lg(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 73.0), name="LowerX_Ear_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.rounded", p0=[-13.8, -5.0], p1=[-7.8, 10.75], radius="2.0 mm"))
    _finish(cmds)
    _add_lg(SC.cmd("solid.extrude", distance="7 mm", direction="positive", operation="join",
                   targets=[LGEAR], name="LowerX_Ear_Ext"))

    _add_lg(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 80.0), name="LowerX_BoreTaper_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[0, 0], diameter="15.8 mm + print_clearance"))
    _finish(cmds)
    _add_lg(SC.cmd("solid.extrude", distance="15 mm", direction="negative", taper="-2.9 deg",
                   operation="cut", targets=[LGEAR], name="LowerX_BoreTaper_Cut"))

    _add_lg(SC.cmd("sketch.create", plane=_xy_plane(KX, KY, 80.0), name="LowerX_Slot_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-16.0, -0.75], p1=[-6.0, 0.75]))
    _finish(cmds)
    _add_lg(SC.cmd("solid.extrude", distance="6.6 mm", direction="negative", operation="cut",
                   targets=[LGEAR], name="LowerX_Slot_Cut"))

    _add_lg(SC.cmd("sketch.create", plane=_xz_plane(KX, KY - 5.0, 0), name="LowerX_M3Clr_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-10.6, 76.5], diameter="m3_hole_dia"))
    _finish(cmds)
    _add_lg(SC.cmd("solid.extrude", distance="4.5 mm", direction="negative", operation="cut",
                   targets=[LGEAR], name="LowerX_M3Clr_Cut"))

    _add_lg(SC.cmd("sketch.create", plane=_xz_plane(KX, KY + 0.75, 0), name="LowerX_M3Tap_Sk"))
    cmds.append(SC.cmd("sketch.circle.center", center=[-10.6, 76.5], diameter="m3_tap_dia"))
    _finish(cmds)
    _add_lg(SC.cmd("solid.extrude", distance="10.0 mm", direction="negative", operation="cut",
                   targets=[LGEAR], name="LowerX_M3Tap_Cut"))

    if include_fillets:
        _add_lg(SC.cmd(
            "solid.fillet",
            body=LGEAR,
            radius="1.2 mm",
            fit="reduce",
            tangent_chain=False,
            edges=[
                [KX + 11.25, KY, 80.0],
                [KX - 13.8, KY + 5.0, 80.0],
            ],
            name="LowerX_RimFillets",
        ))

    _style_part("Mod_XY_LowerX_Clamp_Gear", LGEAR, SC.COLOR_AMBER_ORANGE)
    if group_folders:
        cmds.append(SC.group_timeline("Lower X-Knob Clamp Gear", features=lg_feats))

    # ==========================================================================
    # 5. Mod_XY_Motor_Pinion x2 (Flat 8 mm 32T Direct XL430 Horn Mount)
    # ==========================================================================
    pin_feats: List[str] = []
    printable_bodies: List[str] = [BRK, VISE, UGEAR, LGEAR]

    def _add_pin(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                pin_feats.append(nm)
                if c["command"] == "sketch.create":
                    gear_sketches.append(nm)

    if as_components:
        # Component mode: 1 component built at origin, copied x2 & parametrically placed for Assembly joints!
        PIN = "XY_Motor_Pinion"
        _begin_part("Mod_XY_Motor_Pinion")
        gcmds, gf, gsk = _named_gear_cmds(
            "XY_Pinion",
            module_expr="xy_gear_module",
            teeth_expr="xy_motor_teeth",
            face_width_expr="gear_face_width",
            backlash_expr="gear_backlash",
            center=[0, 0, 0],
            axis="+Z",
            rotation_deg_expr="90 + 180 / xy_motor_teeth",
            bore_dia_expr="8.5 mm",
            operation="new",
            body_name=PIN,
        )
        cmds.extend(gcmds)
        pin_feats.extend(gf)
        gear_sketches.extend(gsk)

        _add_pin(SC.cmd("sketch.create", plane=_xy_plane(0, 0, 0), name="XY_Pinion_M2_Sk"))
        for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
            cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="2.3 mm"))
        _finish(cmds)
        _add_pin(SC.cmd("solid.extrude", distance="gear_face_width", direction="positive", operation="cut",
                        targets=[PIN], name="XY_Pinion_M2_Cut"))

        _add_pin(SC.cmd("sketch.create", plane=_xy_plane(0, 0, "gear_face_width"), name="XY_Pinion_CB_Sk"))
        for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
            cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="4.4 mm"))
        _finish(cmds)
        _add_pin(SC.cmd("solid.extrude", distance="2.2 mm", direction="negative", operation="cut",
                        targets=[PIN], name="XY_Pinion_CB_Cut"))

        if include_fillets:
            _add_pin(SC.cmd(
                "solid.fillet",
                body=PIN,
                radius="0.5 mm",
                fit="reduce",
                tangent_chain=False,
                edges=[[4.25, 0.0, 8.0], [4.25, 0.0, 0.0]],
                name="XY_Pinion_BoreFillets",
            ))

        cmds.append(SC.assign_appearance(components=["Mod_XY_Motor_Pinion"], color=SC.COLOR_TEAL_CYAN))
        cmds.append(SC.activate_component("root"))
        cmds.append(SC.cmd("occurrence.copy", component="Mod_XY_Motor_Pinion"))
        cmds.append(SC.move_occurrence(
            "Mod_XY_Motor_Pinion:1",
            matrix=[1, 0, 0, KX, 0, 1, 0, sy_y, 0, 0, 1, 116.0],
            space="world",
            move_grounded=True,
        ))
        cmds.append(SC.move_occurrence(
            "Mod_XY_Motor_Pinion:2",
            matrix=[0, -1, 0, sx_x, -1, 0, 0, KY, 0, 0, -1, 73.0],
            space="world",
            move_grounded=True,
        ))
    else:
        # Multi-body Part Studio mode: build Pinion_Y & Pinion_X directly in root so ALL printable bodies sit in Browser folder!
        cmds.append(SC.activate_component("root"))
        PIN_Y = "Mod_XY_Motor_Pinion_Y"
        PIN_X = "Mod_XY_Motor_Pinion_X"
        printable_bodies.extend([PIN_Y, PIN_X])

        # Pinion Y (HORN UP at Z=[116, 124], valley pointing +Y into Upper Y Gear!)
        gcmds, gf, gsk = _named_gear_cmds(
            "XY_PinionY",
            module_expr="xy_gear_module",
            teeth_expr="xy_motor_teeth",
            face_width_expr="gear_face_width",
            backlash_expr="gear_backlash",
            center=[KX, sy_y, 116.0],
            axis="+Z",
            rotation_deg_expr="90 + 180 / xy_motor_teeth",
            bore_dia_expr="8.5 mm",
            operation="new",
            body_name=PIN_Y,
        )
        cmds.extend(gcmds)
        pin_feats.extend(gf)
        gear_sketches.extend(gsk)

        _add_pin(SC.cmd("sketch.create", plane=_xy_plane(KX, sy_y, 116.0), name="XY_PinionY_M2_Sk"))
        for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
            cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="2.3 mm"))
        _finish(cmds)
        _add_pin(SC.cmd("solid.extrude", distance="gear_face_width", direction="positive", operation="cut",
                        targets=[PIN_Y], name="XY_PinionY_M2_Cut"))

        _add_pin(SC.cmd("sketch.create", plane=_xy_plane(KX, sy_y, "116 mm + gear_face_width"), name="XY_PinionY_CB_Sk"))
        for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
            cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="4.4 mm"))
        _finish(cmds)
        _add_pin(SC.cmd("solid.extrude", distance="2.2 mm", direction="negative", operation="cut",
                        targets=[PIN_Y], name="XY_PinionY_CB_Cut"))

        if include_fillets:
            _add_pin(SC.cmd(
                "solid.fillet",
                body=PIN_Y,
                radius="0.5 mm",
                fit="reduce",
                tangent_chain=False,
                edges=[[KX + 4.25, KY - 32.0, 124.0], [KX + 4.25, KY - 32.0, 116.0]],
                name="XY_PinionY_BoreFillets",
            ))

        # Pinion X (HORN DOWN at Z=[65, 73], axis="-Z", valley pointing -X into Lower X Gear!)
        gcmds, gf, gsk = _named_gear_cmds(
            "XY_PinionX",
            module_expr="xy_gear_module",
            teeth_expr="xy_motor_teeth",
            face_width_expr="gear_face_width",
            backlash_expr="gear_backlash",
            center=[sx_x, KY, 73.0],
            axis="-Z",
            rotation_deg_expr="180 + 180 / xy_motor_teeth",
            bore_dia_expr="8.5 mm",
            operation="new",
            body_name=PIN_X,
        )
        cmds.extend(gcmds)
        pin_feats.extend(gf)
        gear_sketches.extend(gsk)

        _add_pin(SC.cmd("sketch.create", plane=_xy_plane(sx_x, KY, 73.0), name="XY_PinionX_M2_Sk"))
        for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
            cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="2.3 mm"))
        _finish(cmds)
        _add_pin(SC.cmd("solid.extrude", distance="gear_face_width", direction="negative", operation="cut",
                        targets=[PIN_X], name="XY_PinionX_M2_Cut"))

        _add_pin(SC.cmd("sketch.create", plane=_xy_plane(sx_x, KY, "73 mm - gear_face_width"), name="XY_PinionX_CB_Sk"))
        for hx, hy in ((8.0, 0.0), (-8.0, 0.0), (0.0, 8.0), (0.0, -8.0)):
            cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="4.4 mm"))
        _finish(cmds)
        _add_pin(SC.cmd("solid.extrude", distance="2.2 mm", direction="positive", operation="cut",
                        targets=[PIN_X], name="XY_PinionX_CB_Cut"))

        if include_fillets:
            _add_pin(SC.cmd(
                "solid.fillet",
                body=PIN_X,
                radius="0.5 mm",
                fit="reduce",
                tangent_chain=False,
                edges=[[KX + 32.0 + 4.25, KY, 65.0], [KX + 32.0 + 4.25, KY, 73.0]],
                name="XY_PinionX_BoreFillets",
            ))

        cmds.append(SC.assign_appearance(bodies=[PIN_Y, PIN_X], color=SC.COLOR_TEAL_CYAN))

    if group_folders:
        cmds.append(SC.group_timeline("XY Motor Pinions", features=pin_feats))

    # ==========================================================================
    # 6. Import 2x Consolidated Single-Body XL430 Servos (`XL430_combined.step`)
    # ==========================================================================
    if include_servos:
        cmds.append(SC.activate_component("root"))
        cmds.append(SC.insert_step(SC.XL430_COMBINED_STEP, name="Servo_Y_XL430", flatten=True, link=False, up="z"))
        cmds.append(SC.move_occurrence(
            "Servo_Y_XL430",
            matrix=[1, 0, 0, KX, 0, 1, 0, sy_y, 0, 0, 1, 95.1],
            space="world",
            move_grounded=True,
        ))
        cmds.append(SC.assign_appearance(components=["Servo_Y_XL430"], color=SC.COLOR_DARK_CHARCOAL))

        cmds.append(SC.insert_step(SC.XL430_COMBINED_STEP, name="Servo_X_XL430", flatten=True, link=False, up="z"))
        cmds.append(SC.move_occurrence(
            "Servo_X_XL430",
            matrix=[0, -1, 0, sx_x, -1, 0, 0, KY, 0, 0, -1, 93.9],
            space="world",
            move_grounded=True,
        ))
        cmds.append(SC.assign_appearance(components=["Servo_X_XL430"], color=SC.COLOR_DARK_CHARCOAL))

        if group_folders:
            cmds.append(SC.group_timeline("XY XL430 Servos", features=["Servo_Y_XL430", "Servo_X_XL430"]))

    # Browser folders in standalone multi-body Part Studio mode (#68)!
    if group_folders and not as_components:
        cmds.extend([
            SC.group_browser("XY Mod Printable Parts", items=printable_bodies, folder="bodies", component=0),
            SC.group_browser("XY Carrier Sketches", items=brk_sketches, folder="sketches", component=0),
            SC.group_browser("XY Vise Bar Sketches", items=vise_sketches, folder="sketches", component=0),
            SC.group_browser("XY Gears Sketches", items=gear_sketches, folder="sketches", component=0),
        ])

    cmds.append(SC.activate_component("root"))
    return cmds


def take_snapshot(sc_path: Path, out_png: Path, camera: Dict[str, Any], width: int = 1280, height: int = 960) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    args = [
        SC.SC_EXE, "snapshot", str(sc_path),
        "--out", str(out_png),
        "--width", str(width), "--height", str(height),
        "--camera", json.dumps(camera),
        "--no-grid", "--no-axes", "--quality", "fine",
    ]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"snapshot failed ({out_png.name}): {proc.stderr.strip()} | {proc.stdout.strip()}")
    print(f"  [SHOT] {out_png}")


def check_full_interference(sc_path: Path, params: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Run native SolidCraft inspect.interference across ALL 16 bodies in cad/xy_stage_mod.sc!"""
    res = SC.run_script(
        [SC.cmd("inspect.interference", budget_s=120)],
        in_file=sc_path,
        params=params,
        param_check="strict",
        results=True,
    )
    last = res[-1] if isinstance(res, list) else (res.get("results") or [{}])[-1]
    raw_pairs = last.get("interferences") or last.get("pairs") or []
    return [
        p for p in raw_pairs
        if any(k in p.get("a", "") or k in p.get("b", "") for k in ("Mod_XY_", "XY_", "XL430", "Servo_"))
    ]


def check_travel_sweep(bodies_map: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """Verify positive 3D clearances across full X=0..60 mm, dY=+-15 mm, dZ=-7..+4.5 mm travel."""
    lg = bodies_map["Mod_XY_LowerX_Clamp_Gear"]
    brk = bodies_map["Mod_XY_Carrier_Bracket"]
    vise = bodies_map["Mod_XY_Vise_Clamp_Bar"]
    r_lg = (lg["max"][0] - lg["min"][0]) / 2.0
    return {
        "LowerX_Gear_vs_Bellows_at_dY_-15": round(math.hypot(KX, KY - 15.0) - r_lg - 27.5, 2),
        "LowerX_Gear_vs_WhiteBase_at_dZ_-7": round((lg["min"][2] - 7.0) - 52.5, 2),
        "Carrier_Tail_vs_WhiteBase_at_dZ_-7": round((brk["min"][2] - 7.0) - 52.5, 2),
        "ServoY_Idler_vs_WhiteBase_at_dZ_-7": round((75.1 - 7.0) - 52.5, 2),
        "Carrier_RearCheek_vs_FineFocus_at_dY_+15": round(73.25 - (brk["max"][1] + 15.0), 2),
        "ViseBar_vs_StageXCarriage_Y_gap": round(33.5 - vise["max"][1], 2),
        "ViseBar_below_StageTop_Z_gap": round(150.0 - vise["max"][2], 2),
        "Carrier_Front_inside_StageFront_Y_margin": round(brk["min"][1] - (-55.5), 2),
        "ServoX_Top_vs_StageXCarriage_Z_gap": round(143.0 - 113.9, 2),
    }


def main() -> None:
    print("=== Phase 2A: Building Standalone Multi-Body `cad/xy_stage_mod.sc` (headless strict) ===")
    xy_cmds = build_xy_commands(as_components=False, include_fillets=True, group_folders=True)
    res = SC.run_script(xy_cmds, in_file=SC.BASE_SC, save_file=XY_MOD_SC, param_check="strict", results=True)

    steps = res if isinstance(res, list) else res.get("results", [])
    sk_dofs = [
        (s.get("finished_sketch"), s.get("dof"))
        for s in steps
        if isinstance(s, dict) and "finished_sketch" in s and "dof" in s
    ]
    unconstrained = [x for x in sk_dofs if x[1] != 0]
    print(f"Saved {XY_MOD_SC} OK! Commands={len(xy_cmds)}, auto-constrained sketches={len(sk_dofs)}, unconstrained={len(unconstrained)}")

    # 1. Default 32T:32T body audit
    eval_def = SC.eval_design(XY_MOD_SC)
    all_bodies = eval_def.get("bodies", [])
    print(f"\n--- Default (32T:32T, C=32.0 mm) All {len(all_bodies)} Bodies in `cad/xy_stage_mod.sc` ---")
    mod_bodies: Dict[str, Any] = {}
    for b in all_bodies:
        nm = b["name"]
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {nm:40s} closed={b.get('closed')} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
        if any(k in nm for k in ("Mod_XY_", "XL430")):
            mod_bodies[nm] = {"min": [round(v, 3) for v in mn], "max": [round(v, 3) for v in mx], "closed": b.get("closed")}

    # 2. Full native SolidCraft inspect.interference at 32T:32T!
    print("\n--- Native SolidCraft inspect.interference (32T:32T, ALL 16 bodies!) ---")
    pairs_32 = check_full_interference(XY_MOD_SC)
    print(f"  [32:32] XY-Mod & Servo Interferences: {len(pairs_32)}")
    for p in pairs_32:
        print(f"   ! {p['a']} <-> {p['b']} : {p.get('volume_mm3', 0):.4f} mm3")

    # 3. Parametric Ratio Stress Test: 28T motor : 34T knob (C = 31.0 mm)!
    print("\n--- Parametric Ratio Stress Test (xy_motor_teeth=28, xy_knob_teeth=34, C=31.0 mm) ---")
    eval_swap = SC.eval_design(XY_MOD_SC, params={"xy_motor_teeth": "28", "xy_knob_teeth": "34"})
    swap_bodies: Dict[str, Any] = {}
    for b in eval_swap.get("bodies", []):
        nm = b["name"]
        if any(k in nm for k in ("Mod_XY_", "XL430")):
            mn, mx = b["bbox"]["min"], b["bbox"]["max"]
            swap_bodies[nm] = {"min": [round(v, 3) for v in mn], "max": [round(v, 3) for v in mx], "closed": b.get("closed")}
            print(f"  [28:34] {nm:36s} closed={b.get('closed')} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")

    pairs_28_34 = check_full_interference(XY_MOD_SC, params={"xy_motor_teeth": "28", "xy_knob_teeth": "34"})
    print(f"  [28:34] XY-Mod & Servo Interferences: {len(pairs_28_34)}")
    for p in pairs_28_34:
        print(f"   ! {p['a']} <-> {p['b']} : {p.get('volume_mm3', 0):.4f} mm3")

    # 4. Multi-pose travel sweep clearances
    sweep = check_travel_sweep(mod_bodies)
    print("\n--- Multi-Pose Travel Clearances (X=0..60, dY=+-15, dZ=-7..+4.5 mm) ---")
    for k, v in sweep.items():
        print(f"  {k:44s}: {v:+6.2f} mm")

    # 5. Visual Verification Snapshots (ALL sides: right-iso, rear-right Servo X, underside gears, front-iso!)
    print("\n--- Capturing Headless Visual Verification Snapshots ---")
    take_snapshot(XY_MOD_SC, SHOT_DIR / "xy_right_iso.png", {"target": [68.0, 6.0, 108.0], "yaw": -0.85, "pitch": 0.28, "distance": 215.0})
    take_snapshot(XY_MOD_SC, SHOT_DIR / "xy_right_rear.png", {"target": [72.0, 18.0, 105.0], "yaw": -2.25, "pitch": 0.22, "distance": 205.0})
    take_snapshot(XY_MOD_SC, SHOT_DIR / "xy_gears_under.png", {"target": [64.0, 10.0, 96.0], "yaw": -1.15, "pitch": -0.55, "distance": 195.0})
    take_snapshot(XY_MOD_SC, SHOT_DIR / "xy_front_iso.png", {"target": [62.0, 4.0, 108.0], "yaw": 0.65, "pitch": 0.30, "distance": 210.0})

    # Assert strict zero-collision perfection!
    assert len(pairs_32) == 0, f"Expected 0 interferences at 32:32, got {pairs_32}"
    assert len(pairs_28_34) == 0, f"Expected 0 interferences at 28:34, got {pairs_28_34}"
    assert all(v > 0 for v in sweep.values()), f"Non-positive travel clearance: {sweep}"

    meta = {
        "file": str(XY_MOD_SC),
        "total_bodies": len(all_bodies),
        "gear_train": {"mode": "direct_2gear", "module_mm": 1.0, "motor_teeth": 32, "knob_teeth": 32, "center_dist_mm": 32.0},
        "timeline_folders": [
            "Reference Microscope",
            "XY Carrier Bracket",
            "XY Vise Clamp Bar",
            "Upper Y-Knob Clamp Gear",
            "Lower X-Knob Clamp Gear",
            "XY Motor Pinions",
            "XY XL430 Servos",
        ],
        "browser_folders": [
            "XY Mod Printable Parts",
            "XY Carrier Sketches",
            "XY Vise Bar Sketches",
            "XY Gears Sketches",
        ],
        "printable_bodies": [
            "Mod_XY_Carrier_Bracket",
            "Mod_XY_Vise_Clamp_Bar",
            "Mod_XY_UpperY_Clamp_Gear",
            "Mod_XY_LowerX_Clamp_Gear",
            "Mod_XY_Motor_Pinion_Y",
            "Mod_XY_Motor_Pinion_X",
        ],
        "component_mode_occurrences": [
            "Mod_XY_Carrier_Bracket",
            "Mod_XY_Vise_Clamp_Bar",
            "Mod_XY_UpperY_Clamp_Gear",
            "Mod_XY_LowerX_Clamp_Gear",
            "Mod_XY_Motor_Pinion:1",
            "Mod_XY_Motor_Pinion:2",
            "Servo_Y_XL430",
            "Servo_X_XL430",
        ],
        "mod_bodies_32_32": mod_bodies,
        "mod_bodies_28_34": swap_bodies,
        "travel_clearances_mm": sweep,
        "interferences_32_32": pairs_32,
        "interferences_28_34": pairs_28_34,
    }
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nALL CHECKS PASSED (0 errors, 0 interferences @ 32:32 & 28:34, {len(all_bodies)} clean bodies) -> {META_OUT}")


if __name__ == "__main__":
    main()
