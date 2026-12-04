"""Phase 1 (Native Base Microscope): 100% Native Editable Face-Chained SolidCraft `cad/parts/00_stage_y_table.sc`.

World Coordinates (`Z_stage_top = +150.0 mm`, optical axis `X = Y = 0`), preserving the user's live
110 mm stage depth (`Y = [-55.5, +54.5]`), exact caliper 22.91 mm 3-bay underside rib pockets,
recessed X-guide channel (`Y = [33.25, 45.75], Z = [142.75, 150.0]`), revolved Abbe condenser +
iris lever (`Z = [105.0, 136.5]`), and XY bearing bushing (`(45.5, 24.5), Z = [124.0, 136.5]`).

Face-Chained Architecture (ZERO `type: "custom"` floating inline planes!):
  - ONE named root construction plane `Stage_Top_Plane` (`construct.plane.offset("XY", "150 mm")`)
  - Every subsequent feature attaches directly to real preceding planar faces of `Stage_Y_Table`
    (or built-in origin plane `"XZ"` / face-offset `Iris_Lever_Plane`), so editing `base_stage_thickness`
    or `base_stage_width` propagates cleanly down the entire underside stack!

Single closed solid body `Stage_Y_Table` with 4 clean collapsible timeline folders and direct clickable dims.

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_native_stage_y
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import scripts.sc_helpers as SC

OUT_SC = SC.CAD_DIR / "parts" / "00_stage_y_table.sc"
BODY = "Stage_Y_Table"
KX, KY = 45.5, 24.5


def _fin(cmds: List[SC.Cmd], auto: bool = True) -> None:
    cmds.append(SC.cmd("sketch.finish_auto_constrain" if auto else "sketch.finish"))


def _rect_bar_pts(p0: tuple[float, float], p1: tuple[float, float], width: float) -> List[List[float]]:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    nx, ny = -dy / L * (width / 2.0), dx / L * (width / 2.0)
    return [
        [round(p0[0] + nx, 4), round(p0[1] + ny, 4)],
        [round(p1[0] + nx, 4), round(p1[1] + ny, 4)],
        [round(p1[0] - nx, 4), round(p1[1] - ny, 4)],
        [round(p0[0] - nx, 4), round(p0[1] - ny, 4)],
    ]


def build_stage_y_commands(*, in_master: bool = False) -> List[SC.Cmd]:
    """Build all commands for `Stage_Y_Table` with ZERO `type: "custom"` floating inline planes.

    When `in_master=True`, wires `Stage_Plate_Sk` and `Stage_Plate_Ext` directly to the master's
    live editable `base_stage_width` and `base_stage_thickness` parameters; because every underside
    sketch chains directly onto `Stage_Plate_Ext`'s real bottom face, edits propagate automatically.
    """
    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="Stage_Y_Table")]

    # ------------------------------------------------------------------
    # Folder 1: Stage Plate & 3-Bay Pockets
    # ------------------------------------------------------------------
    f_plate: List[str] = []

    def _p(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in (
            "construct.plane.offset",
            "sketch.create",
            "solid.extrude",
            "solid.revolve",
            "solid.fillet",
            "solid.chamfer",
        ):
            nm = c["params"].get("name")
            if nm:
                f_plate.append(nm)

    # 1a. Single Named Root Plane at Z=+150 mm + Main 122 x 110 x 17 mm Stage Plate (Z=[133, 150])
    _p(SC.cmd("construct.plane.offset", base="XY", offset="150 mm", name="Stage_Top_Plane"))
    _p(SC.cmd("sketch.create", plane="Stage_Top_Plane", name="Stage_Plate_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-61.0, -55.5], p1=[61.0, 54.5]))
    # l1=bot, l2=right, l3=top, l4=left — symmetric width around X=0 with visible dimensions!
    cmds.append(SC.cmd("sketch.dimension", entities=["l1"], value="base_stage_width" if in_master else "122 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l2"], value="110 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["origin", "l2"], value="base_stage_width / 2" if in_master else "61 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["origin", "l3"], value="54.5 mm"))
    _fin(cmds, auto=False)
    _p(SC.cmd(
        "solid.extrude",
        distance="base_stage_thickness" if in_master else "17 mm",
        direction="negative",
        operation="new",
        body_name=BODY,
        name="Stage_Plate_Ext",
    ))

    # 1b. Underside Cavity + Exact 22.91 mm 3-Bay Rib Box Pockets (Z=[133, 145], 12 mm deep)
    #     Sketched DIRECTLY on Stage_Plate_Ext's real -Z bottom face (normal [0,0,-1] -> local u=+X, v=-Y)!
    #     Tracks `base_stage_thickness` automatically with zero manual offset hack!
    _p(SC.cmd(
        "sketch.create",
        plane={"face": [0.0, 0.0, 133.0]},
        project_edges=False,
        name="Underside_Pockets_Sk",
    ))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-54.0, -47.3], p1=[28.0, 47.2]))     # Left/Center cavity (Y=[-47.2, 47.3])
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[32.79, 23.7],  p1=[55.70, 47.2]))    # Bay 1 (Y=[-47.2, -23.7])
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[32.79, -7.8],  p1=[55.70, 18.7]))    # Bay 2 (Y=[-18.7, +7.8])
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[32.79, -47.3], p1=[55.70, -13.3]))   # Bay 3 (Y=[+13.3, +47.3])
    _fin(cmds)
    _p(SC.cmd(
        "solid.extrude",
        distance="12 mm",
        direction="negative",  # -normal = +Z upward into Stage Plate (Z=[133, 145])
        operation="cut",
        targets=[BODY],
        name="Underside_Pockets_Cut",
    ))

    # 1c. Inner Y-Carriage Plate + XY Bearing Block (Z=[136.5, 145.0], 8.5 mm hanging from pocket ceiling)
    #     Sketched DIRECTLY on Left/Center cavity ceiling face (Z=145.0, normal [0,0,-1] -> local u=+X, v=-Y)!
    _p(SC.cmd(
        "sketch.create",
        plane={"face": [0.0, 0.0, 145.0]},
        project_edges=False,
        name="Inner_YCarriage_Sk",
    ))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-54.0, -40.5], p1=[28.0, 43.5]))     # Left/Center plate (Y=[-43.5, 40.5])
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[35.0, -34.0],  p1=[55.7, -15.0]))    # Bay 3 bearing block (Y=[15.0, 34.0])
    _fin(cmds)
    _p(SC.cmd(
        "solid.extrude",
        distance="8.5 mm",
        direction="positive",  # +normal = -Z downward from ceiling Z=145.0 -> 136.5
        operation="join",
        targets=[BODY],
        name="Inner_YCarriage_Ext",
    ))

    # 1d. Stage Outer Vertical Corner Fillets R2.0
    _p(SC.cmd(
        "solid.fillet",
        body=BODY,
        radius="2.0 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[
            [-61.0, -55.5, 141.5],
            [61.0, -55.5, 141.5],
            [61.0, 54.5, 141.5],
            [-61.0, 54.5, 141.5],
        ],
        name="Stage_OuterCorners_R2",
    ))

    cmds.append(SC.group_timeline("Stage Plate & 3-Bay Pockets", features=f_plate))

    # ------------------------------------------------------------------
    # Folder 2: X-Guide Channel & Aperture (attached directly to real top face Z=150.0!)
    # ------------------------------------------------------------------
    f_chan: List[str] = []

    def _c(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.revolve", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_chan.append(nm)

    # 2a. Central d34 mm Optical Aperture Through-Bore + 1.0 mm Top Chamfer
    _c(SC.cmd(
        "sketch.create",
        plane={"face": [0.0, 0.0, 150.0]},
        project_edges=False,
        name="Optical_Aperture_Sk",
    ))
    cmds.append(SC.cmd("sketch.circle.center", center=[0.0, 0.0], diameter="34 mm"))
    _fin(cmds)
    _c(SC.cmd(
        "solid.extrude",
        distance="20 mm",
        direction="negative",
        operation="cut",
        targets=[BODY],
        name="Optical_Aperture_Cut",
    ))

    _c(SC.cmd(
        "solid.chamfer",
        body=BODY,
        distance="1.0 mm",
        edges=[[17.0, 0.0, 150.0]],
        name="Aperture_TopChamfer_1mm",
    ))

    # 2b. Recessed Stage X-Guide Channel Cut (full stage width X=[-W/2, +W/2], Y=[33.25, 45.75], Z=[142.75, 150.0])
    #     Sketched DIRECTLY on Stage_Y_Table real top face Z=150.0 and anchored collinear to projected left/right walls!
    _c(SC.cmd(
        "sketch.create",
        plane={"face": [0.0, 40.0, 150.0]},
        project_edges=False,
        name="X_Guide_Channel_Sk",
    ))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[
            {"edge": [-61.0, 0.0, 150.0], "body": BODY},  # l1: Left edge
            {"edge": [61.0, 0.0, 150.0],  "body": BODY},  # l2: Right edge
            {"edge": [0.0, -55.5, 150.0], "body": BODY},  # l3: Front edge
        ],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-61.0, 33.25], p1=[61.0, 45.75]))
    # l4=bot, l5=right, l6=top, l7=left
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l1", b="l7"))
    cmds.append(SC.cmd("sketch.constraint.collinear", a="l2", b="l5"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l3", "l4"], value="88.75 mm"))
    cmds.append(SC.cmd("sketch.dimension", entities=["l4", "l6"], value="12.50 mm"))
    _fin(cmds, auto=False)
    _c(SC.cmd(
        "solid.extrude",
        distance="7.25 mm",
        direction="negative",
        operation="cut",
        targets=[BODY],
        name="X_Guide_Channel_Cut",
    ))

    cmds.append(SC.group_timeline("X-Guide Channel & Aperture", features=f_chan))

    # ------------------------------------------------------------------
    # Folder 3: Abbe Condenser & Iris (Built-in origin plane "XZ" + Face-chained Iris Lever!)
    # ------------------------------------------------------------------
    f_cond: List[str] = []

    def _k(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in (
            "construct.plane.offset",
            "sketch.create",
            "solid.extrude",
            "solid.revolve",
            "solid.fillet",
            "solid.chamfer",
        ):
            nm = c["params"].get("name")
            if nm:
                f_cond.append(nm)

    # 3a. Revolved Abbe Condenser + Integrated Top Lens Dome (Z=[105, 138], joins Y-Carriage!)
    #     On SolidCraft built-in origin plane "XZ": local u=+X, v=-Z (so Z=+105 -> v=-105)!
    _k(SC.cmd("sketch.create", plane="XZ", name="Abbe_Condenser_Profile_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [0.0, -105.0],
        [23.0, -105.0],
        [23.0, -114.0],
        [25.5, -114.0],
        [25.5, -124.0],
        [19.0, -124.0],
        [19.0, -138.0],
        [17.0, -138.0],
        [17.0, -134.5],
        [14.5, -134.5],
        [14.5, -135.7],
        [0.0, -136.2],
    ], closed=True))
    _fin(cmds)
    _k(SC.cmd(
        "solid.revolve",
        axis="Z",
        angle="360 deg",
        operation="join",
        targets=[BODY],
        name="Abbe_Condenser_Rev",
    ))

    # 3b. Condenser Outer Flange Chamfers 0.8 mm
    _k(SC.cmd(
        "solid.chamfer",
        body=BODY,
        distance="0.8 mm",
        edges=[
            [23.0, 0.0, 105.0],
            [25.5, 0.0, 114.0],
            [25.5, 0.0, 124.0],
        ],
        name="Condenser_EdgeChamfers",
    ))

    # 3c. Protruding Front-Left Iris Lever Arm + d6 mm Knob Tip (chained off Condenser bottom face Z=105.0!)
    #     Condenser bottom face has normal [0,0,-1]: offset="-5.0 mm" lifts to Z=110.0 (local u=+X, v=-Y)!
    _k(SC.cmd(
        "construct.plane.offset",
        base={"face": [0.0, 0.0, 105.0]},
        offset="-5.0 mm",
        name="Iris_Lever_Plane",
    ))
    _k(SC.cmd("sketch.create", plane="Iris_Lever_Plane", name="Iris_Lever_Arm_Sk"))
    arm_pts_world = _rect_bar_pts((-14.0, -12.0), (-28.0, -24.0), 4.5)
    cmds.append(SC.cmd("sketch.line", points=[[x, -y] for x, y in arm_pts_world], closed=True))
    _fin(cmds)
    _k(SC.cmd(
        "solid.extrude",
        distance="3.0 mm",
        direction="negative",  # -normal = +Z upward (Z=[110.0, 113.0])
        operation="join",
        targets=[BODY],
        name="Iris_Lever_Arm_Ext",
    ))

    #     Iris Lever Tip chained directly to Iris_Lever_Arm bottom face (Z=110.0, normal [0,0,-1]) + offset 1.5 mm -> Z=108.5!
    _k(SC.cmd(
        "sketch.create",
        plane={"face": [-24.0, -20.5, 110.0]},
        offset="1.5 mm",
        project_edges=False,
        name="Iris_Lever_Tip_Sk",
    ))
    cmds.append(SC.cmd("sketch.circle.center", center=[-28.0, 24.0], diameter="6.0 mm"))
    _fin(cmds)
    _k(SC.cmd(
        "solid.extrude",
        distance="6.0 mm",
        direction="negative",  # -normal = +Z upward (Z=[108.5, 114.5])
        operation="join",
        targets=[BODY],
        name="Iris_Lever_Tip_Ext",
    ))

    cmds.append(SC.group_timeline("Abbe Condenser & Iris", features=f_cond))

    # ------------------------------------------------------------------
    # Folder 4: XY Bearing Bushing (chained directly down from Bay 3 bearing block Z=136.5 -> 126.5 -> 124.0!)
    # ------------------------------------------------------------------
    f_bush: List[str] = []

    def _b(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.revolve", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_bush.append(nm)

    # 4a. XY Bearing Bushing sketched DIRECTLY on Inner_YCarriage Bay 3 bottom face (Z=136.5, normal [0,0,-1] -> v=-Y)!
    _b(SC.cmd(
        "sketch.create",
        plane={"face": [KX, KY, 136.5]},
        project_edges=False,
        name="XY_Bearing_Bushing_Sk",
    ))
    cmds.append(SC.cmd("sketch.circle.center", center=[KX, -KY], diameter="17.5 mm"))
    _fin(cmds)
    _b(SC.cmd(
        "solid.extrude",
        distance="10.0 mm",
        direction="positive",  # +normal = -Z downward (Z=[126.5, 136.5])
        operation="join",
        targets=[BODY],
        name="XY_Bearing_Bushing_Ext",
    ))

    # 4b. XY Pinion Neck sketched DIRECTLY on XY_Bearing_Bushing bottom face (Z=126.5), concentric to projected rim!
    _b(SC.cmd(
        "sketch.create",
        plane={"face": [KX, KY, 126.5]},
        project_edges=False,
        name="XY_Pinion_Neck_Sk",
    ))
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[{"edge": [KX + 8.75, KY, 126.5], "body": BODY}],
        construction=True,
        projection_link=True,
    ))
    cmds.append(SC.cmd("sketch.circle.center", center="p1", diameter=13.5))
    cmds.append(SC.cmd("sketch.dimension", entities=["c2"], type="diameter", value="13.5 mm"))
    _fin(cmds, auto=False)
    _b(SC.cmd(
        "solid.extrude",
        distance="2.5 mm",
        direction="positive",  # +normal = -Z downward (Z=[124.0, 126.5])
        operation="join",
        targets=[BODY],
        name="XY_Pinion_Neck_Ext",
    ))

    _b(SC.cmd(
        "solid.fillet",
        body=BODY,
        radius="0.8 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[[KX + 8.75, KY, 126.5]],
        name="XY_Bushing_RimFillet",
    ))

    cmds.append(SC.group_timeline("XY Bearing Bushing", features=f_bush))

    # Appearance: Matte Black cast stage
    cmds.append(SC.assign_appearance(bodies=[BODY], color=SC.COLOR_MATTE_BLACK))
    return cmds


def _count_custom_planes(sc_path: Path) -> List[str]:
    with zipfile.ZipFile(sc_path) as zf:
        doc = json.loads(zf.read("document.json"))
    return [
        f.get("name", str(f.get("id")))
        for f in doc.get("features", [])
        if f.get("type") == "sketch" and (f.get("plane") or {}).get("type") == "custom"
    ]


def main() -> None:
    print(f"=== Building Native Tier-0 `{OUT_SC}` (Face-Chained, ZERO custom planes) ===")
    res = SC.run_script(build_stage_y_commands(in_master=False), save_file=OUT_SC, param_check="strict")
    bodies = res.get("bodies", [])
    custom_planes = _count_custom_planes(OUT_SC)
    print(f"Saved {OUT_SC} OK! Bodies: {len(bodies)} | custom_planes={custom_planes}")
    for b in bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        vol = b.get("volume_mm3") or b.get("volume") or 0.0
        print(f"  {b['name']:24s} closed={b['closed']} vol={vol:9.2f} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
    assert len(bodies) == 1 and bodies[0]["name"] == BODY and bodies[0]["closed"], f"Unexpected bodies: {bodies}"
    assert not custom_planes, f"Found forbidden custom planes: {custom_planes}"
    ev = SC.eval_design(OUT_SC)
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    assert not tl_errs, f"Timeline errors: {tl_errs}"
    print("Stage_Y_Table standalone build: 0 errors, 0 custom planes — PASS!")


if __name__ == "__main__":
    main()
