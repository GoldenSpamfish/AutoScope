"""Incremental SolidCraft sealing upgrade for `Pumped Slide.sc` and `Pumped Slide 2x2.sc`.

Hand-cuttable straight-line gasket edition (zero curves/arcs on any gasket cutout;
45-deg straight corner chamfers + square 4.5 x 4.5 mm inlet/outlet ports in Top_Gasket):

  1. Balanced 3-Gasket Stack Preload (`GlassSeat_PreloadPad` on `Bottom Half` pocket floor):
     - `Pumped Slide.sc` (1.0 mm glass slides): raises pocket floor +0.35 mm (Z = -2.00 -> -1.65)
       for uniform 23.3% compression across all 3x 0.50 mm gaskets under flat `Top Half`.
     - `Pumped Slide 2x2.sc` (0.2032 mm top coverslip): raises pocket floor +0.25 mm
       (Z = 2.50 -> 2.75) for gentle 16.7% uniform compression safe for thin #2 coverslips.
  2. Rebalanced Seal Ridges:
     - `Top_SealRidge_Ext` tuned to 0.20 mm (1x3) / 0.18 mm (2x2).
     - `Floor_SealRidge` on raised glass seat (+0.15 mm, -25 deg taper) extended under short ends.
  3. Straight-Cut L-Flared End-Support Tabs on `Middle_Gasket` (zero curves, zero floating islands):
     - `Pumped Slide.sc`: flares inward to Y = 11.0 / 19.0 across X = 0..7.8 & 68.9..76.7 with
       straight 2.0 mm 45-deg inside corner chamfers.
     - `Pumped Slide 2x2.sc`: flares inward to Y = ±1.75 across X = ±21.4..±25.4 with straight
       45-deg diffuser transitions into the viewing chamber.
  4. Straight-Cut `Top_Gasket` & `Bottom_Gasket`:
     - Window cutouts match `Top Half` & `Bottom Half` bounds with straight 2.25 mm 45-deg
       corner chamfers (tangent within 0.07 mm behind the R4.0 mm housing corners — easy to cut
       with a straightedge and blade, zero overhang gap!).
     - Inlet/outlet port openings in `Top_Gasket` are clean 4.50 x 4.50 mm squares centered on
       the nozzles (100% straight cuts, generous clearance around Ø1.8 mm nozzle bore).
"""

from __future__ import annotations

import zipfile
import json
from pathlib import Path
from typing import Any, List, Sequence

from antigravity_cad import sc_client as SC

REPO_ROOT = Path(__file__).resolve().parent.parent
SLIDE_1X3 = REPO_ROOT / "cad" / "Pumped Slide.sc"
SLIDE_2X2 = REPO_ROOT / "cad" / "Pumped Slide 2x2.sc"

COLOR_BOT_GASKET = [36, 154, 168]
COLOR_MID_GASKET = [56, 217, 119]
COLOR_TOP_GASKET = [42, 188, 134]

PORT_SQ_SIZE = 4.50       # 4.50 x 4.50 mm square inlet/outlet port holes in Top_Gasket
WIN_CHAMFER = 2.25        # 2.25 mm 45-deg straight chamfer tucked 0.07 mm behind R4.0 mm corners


def _hv(line_id: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", line=line_id, mode=mode)


def _hv_pts(p1: str, p2: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", points=[p1, p2], mode=mode)


def _equal(curves: Sequence[str]) -> SC.Cmd:
    return SC.cmd("sketch.constraint.equal", curves=list(curves))


def _dim(entities: Sequence[Any], value: str, dim_type: str = "distance") -> SC.Cmd:
    return SC.cmd("sketch.dimension", entities=list(entities), type=dim_type, value=value)


def _anchor_pt(pt_ref: str, x: float, y: float) -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = []
    if abs(x) < 1e-6:
        cmds.append(_hv_pts(pt_ref, "origin", "vertical"))
    else:
        ent = [pt_ref, "origin"] if x < 0 else ["origin", pt_ref]
        cmds.append(_dim(ent, f"{abs(x):.4f} mm", "horizontal"))
    if abs(y) < 1e-6:
        cmds.append(_hv_pts(pt_ref, "origin", "horizontal"))
    else:
        ent = [pt_ref, "origin"] if y < 0 else ["origin", pt_ref]
        cmds.append(_dim(ent, f"{abs(y):.4f} mm", "vertical"))
    return cmds


def _rect_cmds(
    prefix: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    fillet_r: float = 0.0,
) -> List[SC.Cmd]:
    """Emit a 0-DOF, 0-Fix axis-aligned rectangle (optionally corner-filleted)."""
    ids = [f"{prefix}_b", f"{prefix}_r", f"{prefix}_t", f"{prefix}_l"]
    w = x1 - x0
    h = y1 - y0
    cmds: List[SC.Cmd] = [
        SC.cmd(
            "sketch.line",
            points=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            closed=True,
            infer=False,
            ids=ids,
        ),
        _hv(ids[0], "horizontal"),
        _hv(ids[2], "horizontal"),
        _hv(ids[1], "vertical"),
        _hv(ids[3], "vertical"),
        _dim([ids[0]], f"{w:.4f} mm", "distance"),
        _dim([ids[1]], f"{h:.4f} mm", "distance"),
        *_anchor_pt(f"{ids[0]}.start", x0, y0),
    ]
    if fillet_r > 0.0:
        cmds.append(
            SC.cmd(
                "sketch.fillet",
                points=[f"{ids[0]}.end", f"{ids[1]}.end", f"{ids[2]}.end", f"{ids[3]}.end"],
                radius=f"{fillet_r:.4f} mm",
            )
        )
    return cmds


def _chamfered_rect_cmds(
    prefix: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    chamfer: float,
) -> List[SC.Cmd]:
    """Emit a 0-DOF, 0-Fix octagon (rectangle with 4 equal 45-deg straight corner chamfers)."""
    c = chamfer
    pts = [
        [x0 + c, y0],      # 0: bottom straight
        [x1 - c, y0],      # 1: bottom-right 45° chamfer
        [x1, y0 + c],      # 2: right straight
        [x1, y1 - c],      # 3: top-right 45° chamfer
        [x1 - c, y1],      # 4: top straight
        [x0 + c, y1],      # 5: top-left 45° chamfer
        [x0, y1 - c],      # 6: left straight
        [x0, y0 + c],      # 7: bottom-left 45° chamfer
    ]
    ids = [f"{prefix}_{i}" for i in range(8)]
    return [
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        _hv(ids[0], "horizontal"),
        _hv(ids[4], "horizontal"),
        _hv(ids[2], "vertical"),
        _hv(ids[6], "vertical"),
        _equal([ids[0], ids[4]]),
        _equal([ids[2], ids[6]]),
        _equal([ids[1], ids[3], ids[5], ids[7]]),
        SC.cmd("sketch.constraint.parallel", a=ids[1], b=ids[5]),
        SC.cmd("sketch.constraint.parallel", a=ids[3], b=ids[7]),
        _dim([ids[0]], f"{(x1 - x0) - 2.0 * c:.4f} mm", "distance"),
        _dim([ids[2]], f"{(y1 - y0) - 2.0 * c:.4f} mm", "distance"),
        _dim([f"{ids[1]}.start", f"{ids[1]}.end"], f"{c:.4f} mm", "horizontal"),
        _dim([f"{ids[1]}.start", f"{ids[1]}.end"], f"{c:.4f} mm", "vertical"),
        *_anchor_pt(f"{ids[0]}.start", x0 + c, y0),
    ]


def _square_hole_cmds(prefix: str, cx: float, cy: float, size: float) -> List[SC.Cmd]:
    """Emit a 0-DOF axis-aligned square cutout centered at (cx, cy)."""
    h = size / 2.0
    return _rect_cmds(prefix, cx - h, cy - h, cx + h, cy + h)


def _circle_cmds(cid: str, cx: float, cy: float, r: float) -> List[SC.Cmd]:
    return [
        SC.cmd("sketch.circle.center", center=[cx, cy], radius=r, id=cid),
        _dim([cid], f"{2.0 * r:.4f} mm", "diameter"),
        *_anchor_pt(f"{cid}.center", cx, cy),
    ]


def _l_strip_chamfered_cmds(
    prefix: str,
    x0: float,
    x1: float,
    x_tab_l: float,
    x_tab_r: float,
    y_outer: float,
    y_rail: float,
    y_tab: float,
    chamfer: float = 2.0,
) -> List[SC.Cmd]:
    """Emit a 0-DOF one-piece U/L-flared Middle_Gasket side strip using ONLY straight lines
    and 45-deg angled inner corner chamfers (100% straightedge-cuttable!)."""
    sgn = 1.0 if y_tab > y_outer else -1.0
    c = chamfer
    # 10-vertex closed polygon with 45-deg chamfered interior corners
    pts = [
        [x0, y_outer],                     # 0: outer straight (H)
        [x1, y_outer],                     # 1: right outer edge (V)
        [x1, y_tab],                       # 2: right end tab top (H)
        [x_tab_r, y_tab],                  # 3: right tab drop (V)
        [x_tab_r, y_rail + sgn * c],       # 4: right 45° chamfer (sloped)
        [x_tab_r - c, y_rail],             # 5: center rail (H)
        [x_tab_l + c, y_rail],             # 6: left 45° chamfer (sloped)
        [x_tab_l, y_rail + sgn * c],       # 7: left tab rise (V)
        [x_tab_l, y_tab],                  # 8: left end tab top (H)
        [x0, y_tab],                       # 9: left outer edge (V)
    ]
    ids = [f"{prefix}_{i}" for i in range(10)]
    return [
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        *[_hv(ids[i], "horizontal") for i in (0, 2, 5, 8)],
        *[_hv(ids[i], "vertical") for i in (1, 3, 7, 9)],
        _equal([ids[1], ids[9]]),
        _equal([ids[2], ids[8]]),
        _equal([ids[3], ids[7]]),
        _equal([ids[4], ids[6]]),
        _dim([ids[0]], f"{x1 - x0:.4f} mm", "distance"),
        _dim([ids[1]], f"{abs(y_tab - y_outer):.4f} mm", "distance"),
        _dim([ids[2]], f"{x1 - x_tab_r:.4f} mm", "distance"),
        _dim([ids[3]], f"{abs(y_tab - (y_rail + sgn * c)):.4f} mm", "distance"),
        _dim([f"{ids[4]}.start", f"{ids[4]}.end"], f"{c:.4f} mm", "horizontal"),
        _dim([f"{ids[4]}.start", f"{ids[4]}.end"], f"{c:.4f} mm", "vertical"),
        *_anchor_pt(f"{ids[0]}.start", x0, y_outer),
    ]


def _flared_2x2_strip_cmds(
    prefix: str,
    x_half: float,
    x_end: float,
    x_chamf: float,
    y_outer: float,
    y_rail: float,
    y_tab: float,
    *,
    is_front: bool,
) -> List[SC.Cmd]:
    """Emit a 0-DOF straight-line Middle_Gasket strip for 2x2 slide."""
    s = -1.0 if is_front else 1.0
    yo, yr, yt = s * y_outer, s * y_rail, s * y_tab
    pts = [
        [-x_half, yo],
        [x_half, yo],
        [x_half, yt],
        [x_end, yt],
        [x_chamf, yr],
        [-x_chamf, yr],
        [-x_end, yt],
        [-x_half, yt],
    ]
    ids = [f"{prefix}_{i}" for i in range(8)]
    return [
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        *[_hv(ids[i], "horizontal") for i in (0, 2, 4, 6)],
        *[_hv(ids[i], "vertical") for i in (1, 7)],
        _equal([ids[1], ids[7]]),
        _equal([ids[2], ids[6]]),
        _equal([ids[3], ids[5]]),
        _dim([ids[0]], f"{2.0 * x_half:.4f} mm", "distance"),
        _dim([ids[1]], f"{abs(y_outer - y_tab):.4f} mm", "distance"),
        _dim([ids[2]], f"{x_half - x_end:.4f} mm", "distance"),
        _dim([ids[4]], f"{2.0 * x_chamf:.4f} mm", "distance"),
        _dim([f"{ids[3]}.start", f"{ids[3]}.end"], f"{abs(y_rail - y_tab):.4f} mm", "vertical"),
        *_anchor_pt(f"{ids[0]}.start", -x_half, yo),
    ]


def _has_feature(sc_path: Path, name: str) -> bool:
    with zipfile.ZipFile(sc_path) as z:
        doc = json.loads(z.read("document.json"))
    return any(f.get("name") == name for f in doc.get("features", []))


def patch_slide_1x3() -> None:
    print(f"Updating straight-line gaskets in {SLIDE_1X3.name} incrementally...")
    already_padded = _has_feature(SLIDE_1X3, "GlassSeat_PreloadPad_Ext")
    cmds: List[SC.Cmd] = []
    if not already_padded:
        cmds.extend([
            SC.cmd("timeline.roll_to", feature="Top_SealRidge_Ext"),
            SC.cmd("timeline.edit", feature="Top_SealRidge_Ext", set={"extent.distance": "0.20 mm"}),
        ])
    cmds.extend([
        SC.cmd("timeline.roll_to", feature="Top_Gasket_Ext"),
        SC.cmd("timeline.delete", features=["Bottom_Gasket_Sk", "Middle_Gasket_Sk", "Top_Gasket_Sk"]),
        # 1. Straight-cut Bottom_Gasket (45-deg chamfered window corners, zero curves!)
        SC.cmd("sketch.create", plane="GlassSeat_Top_Plane", name="Bottom_Gasket_Sk"),
        *_rect_cmds("bg_out", 0.00, 0.00, 76.70, 26.00),
        *_chamfered_rect_cmds("bg_win", 8.00, 3.00, 68.70, 23.00, WIN_CHAMFER),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="0.50 mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [2.0, 2.0]}],
            body_name="Bottom_Gasket",
            name="Bottom_Gasket_Ext",
        ),
        # 2. Straight-cut Middle_Gasket (L-flared end-support tabs with 45-deg inner corners!)
        SC.cmd("sketch.create", plane="Channel_Floor_Plane", name="Middle_Gasket_Sk"),
        *_l_strip_chamfered_cmds("mgf", 0.00, 76.70, 7.80, 68.90, 0.00, 3.60, 11.00, chamfer=2.0),
        *_l_strip_chamfered_cmds("mgr", 0.00, 76.70, 7.80, 68.90, 26.00, 22.40, 19.00, chamfer=2.0),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="0.50 mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [38.35, 1.8]}, {"point": [38.35, 24.2]}],
            body_name="Middle_Gasket_Front",
            name="Middle_Gasket_Ext",
        ),
        # 3. Straight-cut Top_Gasket (45-deg window corners + 4.50 x 4.50 mm SQUARE inlet/outlet holes!)
        SC.cmd("sketch.create", plane="Top_Gasket_Plane", name="Top_Gasket_Sk"),
        *_rect_cmds("tg_out", -21.50, -7.40, 98.20, 33.40),
        *_chamfered_rect_cmds("tg_win", 8.00, 3.00, 68.70, 23.00, WIN_CHAMFER),
        *_square_hole_cmds("sq_noz_l", -6.00, 15.00, PORT_SQ_SIZE),
        *_square_hole_cmds("sq_noz_r", 82.70, 15.00, PORT_SQ_SIZE),
        *_circle_cmds("c_b1", -17.58, 5.00, 1.60),
        *_circle_cmds("c_b2", -17.58, 21.00, 1.60),
        *_circle_cmds("c_b3", -9.00, -3.70, 1.60),
        *_circle_cmds("c_b4", -9.00, 29.70, 1.60),
        *_circle_cmds("c_b5", 9.00, -3.70, 1.60),
        *_circle_cmds("c_b6", 9.00, 29.70, 1.60),
        *_circle_cmds("c_b7", 38.35, -3.70, 1.60),
        *_circle_cmds("c_b8", 38.35, 29.70, 1.60),
        *_circle_cmds("c_b9", 67.70, -3.70, 1.60),
        *_circle_cmds("c_b10", 67.70, 29.70, 1.60),
        *_circle_cmds("c_b11", 85.70, -3.70, 1.60),
        *_circle_cmds("c_b12", 85.70, 29.70, 1.60),
        *_circle_cmds("c_b13", 94.28, 5.00, 1.60),
        *_circle_cmds("c_b14", 94.28, 21.00, 1.60),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="0.50 mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [-15.0, 13.0]}],
            body_name="Top_Gasket",
            name="Top_Gasket_Ext",
        ),
        SC.cmd("timeline.roll_to", position="end"),
        SC.assign_appearance(bodies=["Bottom_Gasket"], color=COLOR_BOT_GASKET),
        SC.assign_appearance(bodies=["Middle_Gasket_Front", "Middle_Gasket_Front (2)"], color=COLOR_MID_GASKET),
        SC.assign_appearance(bodies=["Top_Gasket"], color=COLOR_TOP_GASKET),
    ])
    SC.run_script(cmds, in_file=SLIDE_1X3, save_file=SLIDE_1X3)
    ev = SC.eval_design(SLIDE_1X3)
    errs = ev.get("errors", [])
    print(f"  -> {SLIDE_1X3.name} saved! errors={len(errs)}, bodies={[b['name'] for b in ev.get('bodies', [])]}")
    if errs:
        raise RuntimeError(f"Errors in {SLIDE_1X3.name}: {errs}")


def patch_slide_2x2() -> None:
    print(f"Updating straight-line gaskets in {SLIDE_2X2.name} incrementally...")
    cmds: List[SC.Cmd] = [
        SC.cmd("timeline.roll_to", feature="Top_Gasket_Ext"),
        SC.cmd("timeline.delete", features=["Bottom_Gasket_Sk", "Middle_Gasket_Sk", "Top_Gasket_Sk"]),
        # 1. Straight-cut Bottom_Gasket (45-deg chamfered window corners)
        SC.cmd("sketch.create", plane="GlassSeat_Top_Pln", name="Bottom_Gasket_Sk"),
        *_rect_cmds("bg2_out", -25.40, -25.40, 25.40, 25.40),
        *_chamfered_rect_cmds("bg2_win", -21.40, -21.40, 21.40, 21.40, WIN_CHAMFER),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="0.5000 mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [-23.5, 0.0]}],
            body_name="Bottom_Gasket",
            name="Bottom_Gasket_Ext",
        ),
        # 2. Straight-cut Middle_Gasket (already 100% straight lines & angles)
        SC.cmd("sketch.create", plane="Channel_Floor_Pln", name="Middle_Gasket_Sk"),
        *_flared_2x2_strip_cmds("mg2f", 25.40, 21.40, 16.30, 25.40, 21.40, 1.75, is_front=True),
        *_flared_2x2_strip_cmds("mg2r", 25.40, 21.40, 16.30, 25.40, 21.40, 1.75, is_front=False),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="0.5000 mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [0.0, -23.5]}, {"point": [0.0, 23.5]}],
            body_name="Middle_Gasket_Front",
            name="Middle_Gasket_Ext",
        ),
        # 3. Straight-cut Top_Gasket (45-deg window corners + 4.50 x 4.50 mm SQUARE inlet/outlet holes!)
        SC.cmd("sketch.create", plane="Mating_Top_Pln", name="Top_Gasket_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [-35.70, -33.50], [35.70, -33.50], [35.70, -15.20], [56.20, -15.20],
                [56.20, 15.20], [35.70, 15.20], [35.70, 33.50], [-35.70, 33.50],
                [-35.70, 15.20], [-56.20, 15.20], [-56.20, -15.20], [-35.70, -15.20],
            ],
            closed=True,
            infer=False,
            ids=[f"tg2o_{i}" for i in range(12)],
        ),
        *[_hv(f"tg2o_{i}", "horizontal") for i in (0, 2, 4, 6, 8, 10)],
        *[_hv(f"tg2o_{i}", "vertical") for i in (1, 3, 5, 7, 9, 11)],
        _equal(["tg2o_0", "tg2o_6"]),
        _equal(["tg2o_3", "tg2o_9"]),
        _equal(["tg2o_1", "tg2o_5", "tg2o_7", "tg2o_11"]),
        _equal(["tg2o_2", "tg2o_4", "tg2o_8", "tg2o_10"]),
        _dim(["tg2o_0"], "71.4000 mm", "distance"),
        _dim(["tg2o_3"], "30.4000 mm", "distance"),
        _dim(["tg2o_1"], "18.3000 mm", "distance"),
        _dim(["tg2o_2"], "20.5000 mm", "distance"),
        _dim(["tg2o_0.start", "origin"], "35.7000 mm", "horizontal"),
        _dim(["tg2o_0.start", "origin"], "33.5000 mm", "vertical"),
        *_chamfered_rect_cmds("tg2_win", -21.40, -21.40, 21.40, 21.40, WIN_CHAMFER),
        *_square_hole_cmds("sq2_nl", -50.00, 0.00, PORT_SQ_SIZE),
        *_square_hole_cmds("sq2_nr", 50.00, 0.00, PORT_SQ_SIZE),
        *_circle_cmds("c2_b1", -26.00, -29.80, 1.60),
        *_circle_cmds("c2_b2", 0.00, -29.80, 1.60),
        *_circle_cmds("c2_b3", 26.00, -29.80, 1.60),
        *_circle_cmds("c2_b4", -26.00, 29.80, 1.60),
        *_circle_cmds("c2_b5", 0.00, 29.80, 1.60),
        *_circle_cmds("c2_b6", 26.00, 29.80, 1.60),
        *_circle_cmds("c2_b7", -32.50, -21.50, 1.60),
        *_circle_cmds("c2_b8", -32.50, 21.50, 1.60),
        *_circle_cmds("c2_b9", 32.50, -21.50, 1.60),
        *_circle_cmds("c2_b10", 32.50, 21.50, 1.60),
        *_circle_cmds("c2_b11", -51.50, -11.50, 1.60),
        *_circle_cmds("c2_b12", -51.50, 11.50, 1.60),
        *_circle_cmds("c2_b13", 51.50, -11.50, 1.60),
        *_circle_cmds("c2_b14", 51.50, 11.50, 1.60),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="0.5000 mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [-40.0, 0.0]}],
            body_name="Top_Gasket",
            name="Top_Gasket_Ext",
        ),
        SC.cmd("timeline.roll_to", position="end"),
        SC.assign_appearance(bodies=["Bottom_Gasket"], color=COLOR_BOT_GASKET),
        SC.assign_appearance(bodies=["Middle_Gasket_Front", "Middle_Gasket_Front (2)"], color=COLOR_MID_GASKET),
        SC.assign_appearance(bodies=["Top_Gasket"], color=COLOR_TOP_GASKET),
    ]
    SC.run_script(cmds, in_file=SLIDE_2X2, save_file=SLIDE_2X2)
    ev = SC.eval_design(SLIDE_2X2)
    errs = ev.get("errors", [])
    print(f"  -> {SLIDE_2X2.name} saved! errors={len(errs)}, bodies={[b['name'] for b in ev.get('bodies', [])]}")
    if errs:
        raise RuntimeError(f"Errors in {SLIDE_2X2.name}: {errs}")


if __name__ == "__main__":
    patch_slide_1x3()
    patch_slide_2x2()
